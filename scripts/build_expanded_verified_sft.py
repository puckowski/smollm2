"""Generate and Chromium-verify expanded Three.js SFT training data."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

from transformers import AutoTokenizer

from smollm2_lora.browser_reward import BrowserRewardScorer, javascript_correctness_reward
from smollm2_lora.eval_threejs import sample_passes
from smollm2_lora.threejs_prompts import SYSTEM_PROMPT

THREE_CDN = "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js"


def _compact_js(js: str) -> str:
    # Preserve string literals while tightening safe operator/punctuation whitespace.
    parts = re.split(r"('(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|`(?:\\.|[^`])*`)", js)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
        else:
            s = re.sub(r"[ \t]+", " ", part)
            s = re.sub(r"\s*([{}();,:])\s*", r"\1", s)
            s = re.sub(r"\s*(=>|===|!==|<=|>=|\+=|-=|\*=|/=|&&|\|\||[=+\-*/<>?])\s*", r"\1", s)
            s = re.sub(r"\bwindow\.(innerWidth|innerHeight|devicePixelRatio)\b", r"\1", s)
            s = re.sub(r"\n+", "\n", s)
            out.append(s)
    return "".join(out).strip()


def _doc(title: str, css: str, body: str, js: str) -> str:
    clean_css = re.sub(r"\s*([{}();,:])\s*", r"\1", re.sub(r"\s+", " ", css).strip())
    clean_body = "".join(line.strip() for line in textwrap.dedent(body).strip().splitlines() if line.strip())
    clean_js = _compact_js(textwrap.dedent(js).strip())
    return (
        "<!doctype html>\n"
        f'<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>\n'
        f"<style>{clean_css}</style></head><body>\n"
        f"{clean_body}\n"
        f'<script type="importmap">{{"imports":{{"three":"{THREE_CDN}"}}}}</script>\n'
        f'<script type="module">{clean_js}</script></body></html>'
    )


def _ortho_city_template(
    title: str,
    prompt: str,
    bg: str,
    ground_color: str,
    road_color: str,
    palette: list[str],
    mover_color: str,
    seed: int,
) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; }}
    canvas {{ display: block; }}
    """
    body = f'<div style="position:fixed;top:10px;left:10px;padding:6px 10px;background:#0009;color:#fff;font:14px system-ui;border-radius:6px">{title}</div>'
    pal_js = ", ".join(palette)
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const frustum = 14;
    let aspect = window.innerWidth / window.innerHeight;
    const camera = new THREE.OrthographicCamera(
      -frustum * aspect, frustum * aspect, frustum, -frustum, 0.1, 100
    );
    camera.position.set(18, 18, 18);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 0.9));
    const sun = new THREE.DirectionalLight(0xfff4d8, 1.3);
    sun.position.set(12, 20, 10);
    scene.add(sun);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(32, 32),
      new THREE.MeshStandardMaterial({{ color: '{ground_color}', roughness: 0.9 }})
    );
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);

    const roadMat = new THREE.MeshStandardMaterial({{ color: '{road_color}', roughness: 0.85 }});
    const roadX = new THREE.Mesh(new THREE.BoxGeometry(30, 0.08, 3.2), roadMat);
    const roadZ = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.08, 30), roadMat);
    roadX.position.y = 0.04;
    roadZ.position.y = 0.04;
    scene.add(roadX, roadZ);

    const colors = [{pal_js}];
    const lots = [
      [-8, -8, 3.2, 5.2, 3.0], [-4, -8, 2.6, 3.6, 2.8], [4, -8, 3.4, 6.4, 3.0], [8, -7, 2.8, 4.2, 2.6],
      [-8, 5, 3.0, 4.8, 3.2], [-4, 7, 2.5, 6.0, 2.5], [4, 5, 3.5, 3.8, 3.4], [8, 8, 2.8, 5.6, 2.8],
      [-9, -3.5, 2.4, 3.2, 2.2], [9, 3.5, 2.6, 4.5, 2.4]
    ];
    lots.forEach(([x, z, w, h, d], idx) => {{
      const height = h + ((idx + {seed}) % 3) * 0.7;
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(w, height, d),
        new THREE.MeshStandardMaterial({{ color: colors[(idx + {seed}) % colors.length], roughness: 0.6 }})
      );
      mesh.position.set(x, height * 0.5, z);
      scene.add(mesh);
    }});

    const movers = [];
    for (let i = 0; i < 4; i++) {{
      const bodyMesh = new THREE.Mesh(
        new THREE.BoxGeometry(1.4, 0.7, 0.8),
        new THREE.MeshStandardMaterial({{ color: i % 2 === 0 ? '{mover_color}' : 0xffd166 }})
      );
      const axis = i < 2 ? 'x' : 'z';
      if (axis === 'z') bodyMesh.rotation.y = Math.PI / 2;
      bodyMesh.position.set(axis === 'x' ? -12 + i * 10 : (i === 2 ? -0.8 : 0.8), 0.45, axis === 'z' ? -12 + (i - 2) * 10 : (i === 0 ? -0.8 : 0.8));
      scene.add(bodyMesh);
      movers.push({{ mesh: bodyMesh, axis, speed: 3.5 + i * 0.7, dir: i % 2 === 0 ? 1 : -1 }});
    }}

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05);
      for (const item of movers) {{
        item.mesh.position[item.axis] += item.speed * item.dir * dt;
        if (item.mesh.position[item.axis] > 14) item.mesh.position[item.axis] = -14;
        if (item.mesh.position[item.axis] < -14) item.mesh.position[item.axis] = 14;
      }}
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      aspect = window.innerWidth / window.innerHeight;
      camera.left = -frustum * aspect;
      camera.right = frustum * aspect;
      camera.top = frustum;
      camera.bottom = -frustum;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _shadow_scene_template(title: str, prompt: str, bg: str, floor_color: str, accent: str) -> tuple[str, str]:
    css = f"html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; }} canvas {{ display: block; }}"
    body = f'<div style="position:fixed;top:10px;left:10px;padding:6px 10px;background:#0009;color:#fff;font:14px system-ui;border-radius:6px">{title}</div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(10, 8, 12);
    camera.lookAt(0, 1.2, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0x6b7b95, 0.35));
    const dirLight = new THREE.DirectionalLight(0xfff1d6, 2.2);
    dirLight.position.set(8, 12, 6);
    dirLight.castShadow = true;
    dirLight.shadow.mapSize.set(1024, 1024);
    dirLight.shadow.camera.near = 1;
    dirLight.shadow.camera.far = 35;
    dirLight.shadow.camera.left = -10;
    dirLight.shadow.camera.right = 10;
    dirLight.shadow.camera.top = 10;
    dirLight.shadow.camera.bottom = -10;
    scene.add(dirLight);

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(24, 24),
      new THREE.MeshStandardMaterial({{ color: '{floor_color}', roughness: 0.85 }})
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const geos = [
      new THREE.BoxGeometry(1.5, 2.6, 1.5),
      new THREE.CylinderGeometry(0.7, 0.9, 2.2, 16),
      new THREE.ConeGeometry(1.0, 2.4, 12),
      new THREE.DodecahedronGeometry(0.95),
      new THREE.TorusKnotGeometry(0.6, 0.22, 48, 8)
    ];
    const palette = ['{accent}', '#38bdf8', '#f59e0b', '#34d399', '#c084fc'];
    const casters = geos.map((geo, i) => {{
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({{ color: palette[i], roughness: 0.45 }}));
      const angle = (i / geos.length) * Math.PI * 2;
      mesh.position.set(Math.cos(angle) * 4.2, 1.5, Math.sin(angle) * 4.2);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      scene.add(mesh);
      return mesh;
    }});

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const elapsed = clock.getElapsedTime();
      dirLight.position.x = Math.cos(elapsed * 0.45) * 9;
      dirLight.position.z = Math.sin(elapsed * 0.45) * 9;
      casters.forEach((mesh, i) => {{
        mesh.rotation.y = elapsed * (0.6 + i * 0.15);
        mesh.position.y = 1.5 + Math.sin(elapsed * 1.8 + i) * 0.35;
      }});
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _object_picker_template(title: str, prompt: str, bg: str, shape_js: str) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; }}
    #hud {{ position: fixed; top: 12px; left: 12px; display: flex; gap: 10px; align-items: center;
      padding: 8px 12px; background: #0f172acc; color: #f8fafc; border-radius: 8px; }}
    button {{ padding: 6px 10px; border: 0; border-radius: 6px; background: #38bdf8; color: #082f49; font-weight: 700; cursor: pointer; }}
    """
    body = '<div id="hud"><span id="score">Collected: 0 / 6</span><button id="resetBtn" type="button">Reset</button></div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 5.5, 11);
    camera.lookAt(0, 1, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));
    const light = new THREE.DirectionalLight(0xffffff, 1.2);
    light.position.set(6, 10, 8);
    scene.add(light);

    const table = new THREE.Mesh(
      new THREE.BoxGeometry(12, 0.4, 5),
      new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.8 }})
    );
    table.position.y = -0.2;
    scene.add(table);

    const scoreEl = document.getElementById('score');
    const resetBtn = document.getElementById('resetBtn');
    const colors = [0xef4444, 0xf97316, 0xeab308, 0x22c55e, 0x3b82f6, 0xa855f7];
    const targets = [];
    let hovered = null;
    let score = 0;

    function spawnTargets() {{
      while (targets.length) scene.remove(targets.pop());
      hovered = null;
      score = 0;
      scoreEl.textContent = 'Collected: 0 / 6';
      colors.forEach((col, i) => {{
        const mesh = new THREE.Mesh(
          {shape_js},
          new THREE.MeshStandardMaterial({{ color: col, emissive: 0x000000, roughness: 0.35 }})
        );
        mesh.position.set(-4.5 + i * 1.8, 1.0, (i % 2 === 0 ? -0.6 : 0.6));
        scene.add(mesh);
        targets.push(mesh);
      }});
    }}
    spawnTargets();

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    function updatePointer(event) {{
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    }}

    renderer.domElement.addEventListener('pointermove', (event) => {{
      updatePointer(event);
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObjects(targets)[0]?.object || null;
      if (hovered && hovered !== hit) {{
        hovered.material.emissive.setHex(0x000000);
        hovered.scale.setScalar(1);
      }}
      hovered = hit;
      if (hovered) {{
        hovered.material.emissive.setHex(0x444444);
        hovered.scale.setScalar(1.15);
      }}
    }});

    renderer.domElement.addEventListener('click', (event) => {{
      updatePointer(event);
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObjects(targets)[0]?.object;
      if (!hit) return;
      scene.remove(hit);
      const idx = targets.indexOf(hit);
      if (idx !== -1) targets.splice(idx, 1);
      if (hovered === hit) hovered = null;
      score += 1;
      scoreEl.textContent = `Collected: ${{score}} / 6`;
    }});

    resetBtn.addEventListener('click', spawnTargets);

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const t = clock.getElapsedTime();
      targets.forEach((m, i) => {{
        m.rotation.y = t + i * 0.5;
        m.position.y = 1.0 + Math.sin(t * 2 + i) * 0.12;
      }});
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _drag_plane_template(title: str, prompt: str, bg: str, item_colors: list[str]) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; user-select: none; -webkit-user-select: none; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; touch-action: none; }}
    #hud {{ position: fixed; top: 12px; left: 12px; display: flex; gap: 10px; align-items: center;
      padding: 8px 12px; background: #0f172acc; color: #f8fafc; border-radius: 8px; }}
    button {{ padding: 6px 10px; border: 0; border-radius: 6px; background: #fbbf24; color: #1e293b; font-weight: 700; cursor: pointer; }}
    """
    body = '<div id="hud"><span id="status">Drag items to arrange on the grid</span><button id="resetBtn" type="button">Reset</button></div>'
    cols = ", ".join(item_colors)
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 11, 12);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));
    const dir = new THREE.DirectionalLight(0xffffff, 1.1);
    dir.position.set(8, 14, 8);
    scene.add(dir);

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 14),
      new THREE.MeshStandardMaterial({{ color: 0x1e293b, roughness: 0.9 }})
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);
    scene.add(new THREE.GridHelper(14, 14, 0x64748b, 0x334155));

    const statusEl = document.getElementById('status');
    const resetBtn = document.getElementById('resetBtn');
    const starts = [[-3, -2], [0, -2], [3, -2], [-2, 2], [2, 2]];
    const palette = [{cols}];
    const items = starts.map(([x, z], i) => {{
      const h = 1 + (i % 2) * 0.5;
      const m = new THREE.Mesh(
        new THREE.BoxGeometry(1.4, h, 1.4),
        new THREE.MeshStandardMaterial({{ color: palette[i % palette.length] }})
      );
      m.position.set(x, h / 2, z);
      scene.add(m);
      return m;
    }});

    const ray = new THREE.Raycaster();
    const ptr = new THREE.Vector2();
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const hitPt = new THREE.Vector3();
    const off = new THREE.Vector3();
    let sel = null;

    function cast(e) {{
      const r = renderer.domElement.getBoundingClientRect();
      ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ptr, camera);
    }}

    renderer.domElement.addEventListener('pointerdown', (e) => {{
      e.preventDefault();
      cast(e);
      const hit = ray.intersectObjects(items)[0];
      if (!hit) return;
      sel = hit.object;
      sel.material.emissive.setHex(0x334155);
      if (ray.ray.intersectPlane(plane, hitPt)) off.copy(sel.position).sub(hitPt);
      statusEl.textContent = 'Dragging...';
    }});

    addEventListener('pointermove', (e) => {{
      if (!sel) return;
      cast(e);
      if (ray.ray.intersectPlane(plane, hitPt)) {{
        sel.position.x = THREE.MathUtils.clamp(hitPt.x + off.x, -6, 6);
        sel.position.z = THREE.MathUtils.clamp(hitPt.z + off.z, -6, 6);
      }}
    }});

    addEventListener('pointerup', () => {{
      if (!sel) return;
      sel.position.x = Math.round(sel.position.x);
      sel.position.z = Math.round(sel.position.z);
      sel.material.emissive.setHex(0);
      statusEl.textContent = `Snapped (${{sel.position.x}},${{sel.position.z}})`;
      sel = null;
    }});

    resetBtn.addEventListener('click', () => {{
      sel = null;
      items.forEach((m, i) => {{ m.position.x = starts[i][0]; m.position.z = starts[i][1]; m.material.emissive.setHex(0); }});
      statusEl.textContent = 'Reset';
    }});

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const t = clock.getElapsedTime();
      items.forEach((m, i) => {{ if (m !== sel) m.rotation.y = Math.sin(t + i) * 0.12; }});
      renderer.render(scene, camera);
    }});
    addEventListener('resize', () => {{
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(innerWidth, innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _pointer_lock_template(title: str, prompt: str, bg: str, wall_col: str, floor_col: str) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; }}
    #overlay {{ position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
      background: #0008; color: #fff; cursor: pointer; font-size: 18px; }}
    #hud {{ position: fixed; top: 10px; left: 10px; padding: 6px 10px; background: #0009; color: #fff; border-radius: 6px; font-size: 14px; }}
    """
    body = f'<div id="hud">{title} - WASD to move, mouse to look</div><div id="overlay">Click to Start Pointer Lock</div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(70, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 1.7, 6);
    camera.rotation.order = 'YXZ';

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.1));
    const lamp = new THREE.PointLight(0xfff3d6, 18, 25);
    lamp.position.set(0, 5, 0);
    scene.add(lamp);

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(18, 18),
      new THREE.MeshStandardMaterial({{ color: '{floor_col}', roughness: 0.85 }})
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);

    const wallMat = new THREE.MeshStandardMaterial({{ color: '{wall_col}', roughness: 0.8 }});
    [[0, 3, -9, 18, 6, 0.4], [0, 3, 9, 18, 6, 0.4], [-9, 3, 0, 0.4, 6, 18], [9, 3, 0, 0.4, 6, 18]].forEach(([x, y, z, w, h, d]) => {{
      const wall = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), wallMat);
      wall.position.set(x, y, z);
      scene.add(wall);
    }});

    const exhibitColors = [0xf43f5e, 0x38bdf8, 0xfbbf24, 0x34d399];
    const exhibits = exhibitColors.map((col, i) => {{
      const mesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.9),
        new THREE.MeshStandardMaterial({{ color: col, roughness: 0.35 }})
      );
      mesh.position.set(-4.5 + i * 3, 1.6, -4 + (i % 2) * 3);
      scene.add(mesh);
      return mesh;
    }});

    const overlay = document.getElementById('overlay');
    const keys = {{}};
    let yaw = 0;
    let pitch = 0;

    overlay.addEventListener('click', () => {{
      renderer.domElement.requestPointerLock?.();
      overlay.style.display = 'none';
    }});
    document.addEventListener('pointerlockchange', () => {{
      overlay.style.display = document.pointerLockElement === renderer.domElement ? 'none' : 'flex';
    }});
    window.addEventListener('mousemove', (event) => {{
      if (document.pointerLockElement !== renderer.domElement) return;
      yaw -= event.movementX * 0.0025;
      pitch = THREE.MathUtils.clamp(pitch - event.movementY * 0.0025, -1.2, 1.2);
      camera.rotation.set(pitch, yaw, 0);
    }});
    window.addEventListener('keydown', (event) => {{ keys[event.code] = true; }});
    window.addEventListener('keyup', (event) => {{ keys[event.code] = false; }});

    const clock = new THREE.Clock();
    const forward = new THREE.Vector3();
    const right = new THREE.Vector3();

    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.getElapsedTime();
      exhibits.forEach((m, i) => {{ m.rotation.y = t + i; }});

      forward.set(-Math.sin(yaw), 0, -Math.cos(yaw));
      right.set(Math.cos(yaw), 0, -Math.sin(yaw));
      const move = new THREE.Vector3();
      if (keys.KeyW) move.add(forward);
      if (keys.KeyS) move.sub(forward);
      if (keys.KeyD) move.add(right);
      if (keys.KeyA) move.sub(right);
      if (move.lengthSq() > 0) {{
        move.normalize().multiplyScalar(5.0 * dt);
        camera.position.add(move);
        camera.position.x = THREE.MathUtils.clamp(camera.position.x, -8, 8);
        camera.position.z = THREE.MathUtils.clamp(camera.position.z, -8, 8);
      }}
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _camera_modes_template(title: str, prompt: str, bg: str, vehicle_col: str) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; }}
    #hud {{ position: fixed; top: 12px; left: 12px; padding: 8px 12px; background: #0f172acc; color: #fff; border-radius: 8px; font-size: 14px; }}
    """
    body = '<div id="hud">Camera: <strong id="camMode">1 - Chase</strong> | Arrow keys to drive | Keys 1/2/3 switch camera</div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 150);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));
    const sun = new THREE.DirectionalLight(0xffffff, 1.2);
    sun.position.set(10, 18, 8);
    scene.add(sun);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(40, 40),
      new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.9 }})
    );
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);
    scene.add(new THREE.GridHelper(36, 18, 0x94a3b8, 0x475569));

    const vehicle = new THREE.Group();
    const chassis = new THREE.Mesh(
      new THREE.BoxGeometry(1.5, 0.7, 2.8),
      new THREE.MeshStandardMaterial({{ color: '{vehicle_col}', roughness: 0.4 }})
    );
    chassis.position.y = 0.55;
    const cabin = new THREE.Mesh(
      new THREE.BoxGeometry(1.2, 0.5, 1.3),
      new THREE.MeshStandardMaterial({{ color: 0xe2e8f0 }})
    );
    cabin.position.set(0, 1.1, -0.2);
    vehicle.add(chassis, cabin);
    scene.add(vehicle);

    const camModeEl = document.getElementById('camMode');
    const keys = {{}};
    let mode = 1;
    let speed = 0;

    window.addEventListener('keydown', (event) => {{
      keys[event.code] = true;
      if (event.key === '1') {{ mode = 1; camModeEl.textContent = '1 - Chase'; }}
      if (event.key === '2') {{ mode = 2; camModeEl.textContent = '2 - Hood'; }}
      if (event.key === '3') {{ mode = 3; camModeEl.textContent = '3 - Overhead'; }}
    }});
    window.addEventListener('keyup', (event) => {{ keys[event.code] = false; }});

    const clock = new THREE.Clock();
    const targetCam = new THREE.Vector3();
    const lookPoint = new THREE.Vector3();

    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05);
      if (keys.ArrowUp) speed = Math.min(speed + 14 * dt, 11);
      else if (keys.ArrowDown) speed = Math.max(speed - 14 * dt, -6);
      else speed *= Math.pow(0.15, dt);

      if (keys.ArrowLeft) vehicle.rotation.y += 2.2 * dt;
      if (keys.ArrowRight) vehicle.rotation.y -= 2.2 * dt;

      vehicle.position.x -= Math.sin(vehicle.rotation.y) * speed * dt;
      vehicle.position.z -= Math.cos(vehicle.rotation.y) * speed * dt;
      vehicle.position.x = THREE.MathUtils.clamp(vehicle.position.x, -16, 16);
      vehicle.position.z = THREE.MathUtils.clamp(vehicle.position.z, -16, 16);

      if (mode === 1) {{
        targetCam.set(
          vehicle.position.x + Math.sin(vehicle.rotation.y) * 7,
          4.0,
          vehicle.position.z + Math.cos(vehicle.rotation.y) * 7
        );
        camera.position.lerp(targetCam, 1 - Math.exp(-6 * dt));
        camera.lookAt(vehicle.position.x, 1.0, vehicle.position.z);
      }} else if (mode === 2) {{
        camera.position.set(
          vehicle.position.x - Math.sin(vehicle.rotation.y) * 0.4,
          1.45,
          vehicle.position.z - Math.cos(vehicle.rotation.y) * 0.4
        );
        lookPoint.set(
          vehicle.position.x - Math.sin(vehicle.rotation.y) * 8,
          1.1,
          vehicle.position.z - Math.cos(vehicle.rotation.y) * 8
        );
        camera.lookAt(lookPoint);
      }} else {{
        camera.position.set(0, 28, 0.1);
        camera.lookAt(0, 0, 0);
      }}
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _checkpoint_racer_template(title: str, prompt: str, bg: str, racer_col: str) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; }}
    #hud {{ position: fixed; top: 12px; left: 12px; padding: 8px 12px; background: #0f172acc; color: #fff; border-radius: 8px; font-size: 14px; }}
    """
    body = '<div id="hud">Gate: <span id="gate">1 / 4</span> | Lap: <span id="lap">0.0s</span></div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 150);
    camera.position.set(0, 18, 12);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));
    const sun = new THREE.DirectionalLight(0xffffff, 1.1);
    sun.position.set(10, 20, 10);
    scene.add(sun);

    const track = new THREE.Mesh(
      new THREE.PlaneGeometry(44, 44),
      new THREE.MeshStandardMaterial({{ color: 0x1e293b, roughness: 0.9 }})
    );
    track.rotation.x = -Math.PI / 2;
    scene.add(track);

    const gateCoords = [[0, -10], [11, 0], [0, 10], [-11, 0]];
    const gates = gateCoords.map(([x, z], idx) => {{
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(2.1, 0.2, 12, 24),
        new THREE.MeshStandardMaterial({{ color: idx === 0 ? 0x22c55e : 0x64748b }})
      );
      ring.position.set(x, 1.5, z);
      if (idx % 2 === 1) ring.rotation.y = Math.PI / 2;
      scene.add(ring);
      return ring;
    }});

    const car = new THREE.Mesh(
      new THREE.BoxGeometry(1.3, 0.6, 2.4),
      new THREE.MeshStandardMaterial({{ color: '{racer_col}', roughness: 0.35 }})
    );
    car.position.set(0, 0.4, 2);
    scene.add(car);

    const gateEl = document.getElementById('gate');
    const lapEl = document.getElementById('lap');
    const keys = {{}};
    let speed = 0;
    let currentGate = 0;
    let lapTime = 0;

    window.addEventListener('keydown', (event) => {{ keys[event.code] = true; }});
    window.addEventListener('keyup', (event) => {{ keys[event.code] = false; }});

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05);
      lapTime += dt;
      if (keys.ArrowUp) speed = Math.min(speed + 16 * dt, 13);
      else if (keys.ArrowDown) speed = Math.max(speed - 14 * dt, -5);
      else speed *= Math.pow(0.2, dt);

      if (keys.ArrowLeft) car.rotation.y += 2.6 * dt;
      if (keys.ArrowRight) car.rotation.y -= 2.6 * dt;

      car.position.x -= Math.sin(car.rotation.y) * speed * dt;
      car.position.z -= Math.cos(car.rotation.y) * speed * dt;
      car.position.x = THREE.MathUtils.clamp(car.position.x, -19, 19);
      car.position.z = THREE.MathUtils.clamp(car.position.z, -19, 19);

      const target = gates[currentGate];
      if (car.position.distanceTo(new THREE.Vector3(target.position.x, 0.4, target.position.z)) < 2.6) {{
        target.material.color.setHex(0x64748b);
        currentGate = (currentGate + 1) % gates.length;
        if (currentGate === 0) lapTime = 0;
        gates[currentGate].material.color.setHex(0x22c55e);
        gateEl.textContent = `${{currentGate + 1}} / ${{gates.length}}`;
      }}
      lapEl.textContent = `${{lapTime.toFixed(1)}}s`;

      camera.position.lerp(new THREE.Vector3(car.position.x, 18, car.position.z + 10), 1 - Math.exp(-5 * dt));
      camera.lookAt(car.position.x, 0, car.position.z);
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _touch_controls_template(title: str, prompt: str, bg: str, player_col: str) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; touch-action: none; user-select: none; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; touch-action: none; }}
    #pad {{ position: fixed; bottom: 16px; left: 16px; display: grid; grid-template-columns: repeat(3, 48px); gap: 6px; }}
    #camBtns {{ position: fixed; bottom: 16px; right: 16px; display: flex; gap: 8px; }}
    .ctrl {{ height: 48px; min-width: 48px; border: 0; border-radius: 10px; background: #1e293bcc; color: #fff; font-weight: 700; touch-action: none; }}
    """
    body = """
    <div id="pad">
      <div></div><button class="ctrl" data-act="up">U</button><div></div>
      <button class="ctrl" data-act="left">L</button><button class="ctrl" data-act="down">D</button><button class="ctrl" data-act="right">R</button>
    </div>
    <div id="camBtns">
      <button class="ctrl" data-act="camL">Cam L</button>
      <button class="ctrl" data-act="camR">Cam R</button>
    </div>
    """
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 100);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));
    const dir = new THREE.DirectionalLight(0xffffff, 1.1);
    dir.position.set(8, 12, 8);
    scene.add(dir);

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(24, 24),
      new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.9 }})
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);
    scene.add(new THREE.GridHelper(24, 12, 0x94a3b8, 0x475569));

    const player = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.45, 0.9, 6, 12),
      new THREE.MeshStandardMaterial({{ color: '{player_col}', roughness: 0.35 }})
    );
    player.position.y = 0.9;
    scene.add(player);

    const state = {{ up: false, down: false, left: false, right: false, camL: false, camR: false }};
    document.querySelectorAll('.ctrl').forEach((btn) => {{
      const act = btn.dataset.act;
      const on = (e) => {{ e.preventDefault(); state[act] = true; }};
      const off = (e) => {{ e.preventDefault(); state[act] = false; }};
      btn.addEventListener('pointerdown', on);
      btn.addEventListener('pointerup', off);
      btn.addEventListener('pointerleave', off);
      btn.addEventListener('touchstart', on, {{ passive: false }});
      btn.addEventListener('touchend', off, {{ passive: false }});
    }});

    const keys = {{}};
    window.addEventListener('keydown', (e) => {{ keys[e.code] = true; }});
    window.addEventListener('keyup', (e) => {{ keys[e.code] = false; }});

    let camAngle = 0;
    const clock = new THREE.Clock();
    const dirVec = new THREE.Vector3();

    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05);
      if (state.camL) camAngle += 1.8 * dt;
      if (state.camR) camAngle -= 1.8 * dt;

      let mx = 0;
      let mz = 0;
      if (state.up || keys.KeyW || keys.ArrowUp) mz -= 1;
      if (state.down || keys.KeyS || keys.ArrowDown) mz += 1;
      if (state.left || keys.KeyA || keys.ArrowLeft) mx -= 1;
      if (state.right || keys.KeyD || keys.ArrowRight) mx += 1;

      if (mx !== 0 || mz !== 0) {{
        dirVec.set(mx, 0, mz).normalize().applyAxisAngle(new THREE.Vector3(0, 1, 0), camAngle);
        player.position.addScaledVector(dirVec, 6.0 * dt);
        player.position.x = THREE.MathUtils.clamp(player.position.x, -10, 10);
        player.position.z = THREE.MathUtils.clamp(player.position.z, -10, 10);
      }}

      camera.position.set(
        player.position.x + Math.sin(camAngle) * 9,
        6.5,
        player.position.z + Math.cos(camAngle) * 9
      );
      camera.lookAt(player.position.x, 0.9, player.position.z);
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _sequence_memory_template(title: str, prompt: str, bg: str) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; }}
    #hud {{ position: fixed; top: 12px; left: 12px; display: flex; gap: 10px; align-items: center;
      padding: 8px 12px; background: #0f172acc; color: #fff; border-radius: 8px; }}
    button {{ padding: 6px 10px; border: 0; border-radius: 6px; background: #38bdf8; color: #082f49; font-weight: 700; cursor: pointer; }}
    """
    body = '<div id="hud">Round: <span id="round">1</span> | <span id="status">Watch sequence</span><button id="restartBtn" type="button">Restart</button></div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 7.5, 8.5);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));
    const dir = new THREE.DirectionalLight(0xffffff, 1.1);
    dir.position.set(5, 10, 6);
    scene.add(dir);

    const roundEl = document.getElementById('round');
    const statusEl = document.getElementById('status');
    const restartBtn = document.getElementById('restartBtn');

    const padData = [
      [-1.8, -1.8, 0xef4444], [1.8, -1.8, 0x3b82f6],
      [-1.8, 1.8, 0x22c55e], [1.8, 1.8, 0xeab308]
    ];
    const pads = padData.map(([x, z, col], idx) => {{
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(2.6, 0.6, 2.6),
        new THREE.MeshStandardMaterial({{ color: col, emissive: 0x000000, roughness: 0.35 }})
      );
      mesh.position.set(x, 0.3, z);
      mesh.userData.index = idx;
      mesh.userData.flash = 0;
      scene.add(mesh);
      return mesh;
    }});

    let sequence = [];
    let inputIndex = 0;
    let phase = 'play';
    let playIndex = 0;
    let timer = 0.5;

    function startGame() {{
      sequence = [Math.floor(Math.random() * 4)];
      inputIndex = 0;
      playIndex = 0;
      phase = 'play';
      timer = 0.5;
      roundEl.textContent = '1';
      statusEl.textContent = 'Watch sequence';
    }}
    startGame();

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    renderer.domElement.addEventListener('click', (event) => {{
      if (phase !== 'input') return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObjects(pads)[0]?.object;
      if (!hit) return;
      const idx = hit.userData.index;
      hit.userData.flash = 0.35;
      if (idx !== sequence[inputIndex]) {{
        phase = 'error';
        statusEl.textContent = 'Wrong pad! Click Restart';
        return;
      }}
      inputIndex += 1;
      if (inputIndex >= sequence.length) {{
        sequence.push(Math.floor(Math.random() * 4));
        inputIndex = 0;
        playIndex = 0;
        phase = 'play';
        timer = 0.6;
        roundEl.textContent = String(sequence.length);
        statusEl.textContent = 'Correct! Watch next';
      }}
    }});

    restartBtn.addEventListener('click', startGame);

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05);
      if (phase === 'play') {{
        timer -= dt;
        if (timer <= 0) {{
          if (playIndex < sequence.length) {{
            pads[sequence[playIndex]].userData.flash = 0.45;
            playIndex += 1;
            timer = 0.65;
          }} else {{
            phase = 'input';
            statusEl.textContent = 'Your turn';
          }}
        }}
      }}
      for (const pad of pads) {{
        pad.userData.flash = Math.max(0, pad.userData.flash - dt);
        const active = pad.userData.flash > 0;
        pad.material.emissive.setHex(active ? 0x666666 : 0x000000);
        pad.position.y = active ? 0.55 : 0.3;
      }}
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _tower_defense_template(title: str, prompt: str, bg: str, enemy_col: str) -> tuple[str, str]:
    css = f"body{{margin:0;overflow:hidden;background:{bg};font:14px system-ui}}canvas{{display:block}}#hud{{position:fixed;top:8px;left:8px;padding:6px 10px;background:#0f172acc;color:#fff}}"
    body = '<div id="hud">Gold:<span id="g">120</span> Lives:<span id="l">5</span> Wave:<span id="w">1</span> Score:<span id="s">0</span> <span id="m">Click pads</span></div>'
    js = f"""
    import * as THREE from 'three';
    const sc = new THREE.Scene(); sc.background = new THREE.Color('{bg}');
    const cam = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
    cam.position.set(0, 15, 14); cam.lookAt(0, 0, 0);
    const ren = new THREE.WebGLRenderer({{ antialias: true }});
    ren.setSize(innerWidth, innerHeight); document.body.appendChild(ren.domElement);
    sc.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.1));
    const mk = (g, c) => new THREE.Mesh(g, new THREE.MeshStandardMaterial({{ color: c }}));
    const gnd = mk(new THREE.PlaneGeometry(24, 18), 0x1e293b); gnd.rotation.x = -Math.PI / 2; sc.add(gnd);
    const pts = [new THREE.Vector3(-9, 0.4, -3), new THREE.Vector3(0, 0.4, -3), new THREE.Vector3(0, 0.4, 3), new THREE.Vector3(9, 0.4, 3)];
    [[-4.5, -3, 10, 1.4], [0, 0, 1.4, 7.4], [4.5, 3, 10, 1.4]].forEach(([x, z, w, d]) => {{
      const s = mk(new THREE.BoxGeometry(w, 0.1, d), 0x64748b); s.position.set(x, 0.05, z); sc.add(s);
    }});
    const base = mk(new THREE.BoxGeometry(1.6, 1.6, 1.6), 0x38bdf8); base.position.set(9, 0.8, 3); sc.add(base);
    const pads = [[-5, -0.5], [3, -0.5], [3, 0.8], [-3, 2]].map(([x, z]) => {{
      const p = mk(new THREE.CylinderGeometry(0.8, 0.9, 0.2, 8), 0x22c55e); p.position.set(x, 0.1, z); sc.add(p); return p;
    }});
    const $ = (id) => document.getElementById(id);
    let gold = 120, lives = 5, score = 0, spawned = 0, st = 0.3;
    const towers = [], enemies = [], shots = [], ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
    const eGeo = new THREE.BoxGeometry(0.9, 0.9, 0.9), pGeo = new THREE.SphereGeometry(0.18), tGeo = new THREE.BoxGeometry(0.8, 1, 1.2);
    ren.domElement.addEventListener('click', (e) => {{
      const r = ren.domElement.getBoundingClientRect();
      ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ptr, cam);
      const h = ray.intersectObjects(pads)[0]?.object;
      if (!h || h.userData.b || gold < 40) return;
      h.userData.b = true; h.material.color.setHex(0x475569); $('g').textContent = gold -= 40;
      const t = mk(tGeo, 0xf59e0b); t.position.set(h.position.x, 0.6, h.position.z); sc.add(t); towers.push({{ m: t, cd: 0 }});
    }});
    const clk = new THREE.Clock();
    ren.setAnimationLoop(() => {{
      const dt = Math.min(clk.getDelta(), 0.05);
      if (lives > 0 && score < 120 && (st -= dt) <= 0) {{
        st = 1.6; $('w').textContent = 1 + Math.floor(++spawned / 5);
        const m = mk(eGeo, '{enemy_col}'); m.position.copy(pts[0]); sc.add(m); enemies.push({{ m, wp: 1, hp: 3 }});
      }}
      for (let i = enemies.length - 1; i >= 0; i--) {{
        const e = enemies[i], v = pts[e.wp].clone().sub(e.m.position);
        if (v.length() < 0.25) {{
          if (++e.wp >= pts.length) {{ sc.remove(e.m); enemies.splice(i, 1); $('l').textContent = lives = Math.max(0, lives - 1); if (!lives) $('m').textContent = 'Loss'; }}
        }} else e.m.position.addScaledVector(v.normalize(), 3.4 * dt);
      }}
      towers.forEach((t) => {{
        t.cd = Math.max(0, t.cd - dt);
        const tgt = enemies.find((e) => e.m.position.distanceTo(t.m.position) < 7);
        if (tgt) {{
          t.m.lookAt(tgt.m.position.x, 0.6, tgt.m.position.z);
          if (t.cd <= 0) {{
            t.cd = 0.6; const p = mk(pGeo, 0xfef08a); p.position.copy(t.m.position); sc.add(p); shots.push({{ m: p, tgt }});
          }}
        }}
      }});
      for (let i = shots.length - 1; i >= 0; i--) {{
        const s = shots[i];
        if (!enemies.includes(s.tgt)) {{ sc.remove(s.m); shots.splice(i, 1); continue; }}
        const d = s.tgt.m.position.clone().sub(s.m.position);
        if (d.length() < 0.45) {{
          sc.remove(s.m); shots.splice(i, 1);
          if (--s.tgt.hp <= 0) {{ sc.remove(s.tgt.m); enemies.splice(enemies.indexOf(s.tgt), 1); $('g').textContent = gold += 20; $('s').textContent = score += 15; if (score >= 120) $('m').textContent = 'Win'; }}
        }} else s.m.position.addScaledVector(d.normalize(), 12 * dt);
      }}
      ren.render(sc, cam);
    }});
    addEventListener('resize', () => {{ cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); ren.setSize(innerWidth, innerHeight); }});
    """
    return prompt, _doc(title, css, body, js)


def _multi_room_tour_template(title: str, prompt: str, bg: str, labels: tuple[str, str, str]) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; }}
    #hud {{ position: fixed; top: 12px; left: 12px; display: flex; gap: 10px; align-items: center;
      padding: 8px 12px; background: #0f172acc; color: #fff; border-radius: 8px; }}
    button {{ padding: 6px 10px; border: 0; border-radius: 6px; background: #38bdf8; color: #082f49; font-weight: 700; cursor: pointer; }}
    """
    body = f'<div id="hud"><span id="roomLabel">{labels[0]}</span><button id="toggleBtn" type="button">Pause</button></div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(-10, 2.5, 4);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0x94a3b8, 0.5));
    const roomConfigs = [
      {{ x: -10, light: 0xffb703, label: '{labels[0]}', col: 0xf43f5e }},
      {{ x: 0, light: 0x38bdf8, label: '{labels[1]}', col: 0x22c55e }},
      {{ x: 10, light: 0xfbbf24, label: '{labels[2]}', col: 0xa855f7 }}
    ];
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(34, 12),
      new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.85 }})
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);

    const wallMat = new THREE.MeshStandardMaterial({{ color: 0x475569, roughness: 0.8 }});
    const backWall = new THREE.Mesh(new THREE.BoxGeometry(34, 6, 0.4), wallMat);
    backWall.position.set(0, 3, -5);
    scene.add(backWall);

    [-5, 5].forEach((dx) => {{
      const leftPart = new THREE.Mesh(new THREE.BoxGeometry(0.4, 6, 3.2), wallMat);
      leftPart.position.set(dx, 3, -3.4);
      const rightPart = new THREE.Mesh(new THREE.BoxGeometry(0.4, 6, 3.2), wallMat);
      rightPart.position.set(dx, 3, 3.4);
      scene.add(leftPart, rightPart);
    }});

    const sculptures = roomConfigs.map((cfg, i) => {{
      const pl = new THREE.PointLight(cfg.light, 16, 16);
      pl.position.set(cfg.x, 4.5, 0);
      scene.add(pl);
      const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(0.8, 1.0, 1.0, 16), wallMat);
      pedestal.position.set(cfg.x, 0.5, -1.5);
      scene.add(pedestal);
      const geo = i === 0 ? new THREE.TorusKnotGeometry(0.6, 0.2, 40, 8) : (i === 1 ? new THREE.IcosahedronGeometry(0.85) : new THREE.OctahedronGeometry(0.9));
      const piece = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({{ color: cfg.col, roughness: 0.3 }}));
      piece.position.set(cfg.x, 2.0, -1.5);
      scene.add(piece);
      return piece;
    }});

    const labelEl = document.getElementById('roomLabel');
    const toggleBtn = document.getElementById('toggleBtn');
    let paused = false;
    let tourTime = 0;

    toggleBtn.addEventListener('click', () => {{
      paused = !paused;
      toggleBtn.textContent = paused ? 'Resume' : 'Pause';
    }});

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05);
      if (!paused) tourTime += dt * 0.45;
      const roomX = Math.sin(tourTime) * 10;
      camera.position.set(roomX, 2.6, 4.8);
      camera.lookAt(roomX, 1.8, -1.5);
      const activeIdx = roomX < -4 ? 0 : (roomX > 4 ? 2 : 1);
      labelEl.textContent = roomConfigs[activeIdx].label;
      sculptures.forEach((s, i) => {{ s.rotation.y += (paused ? 0 : dt * (0.8 + i * 0.2)); }});
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _transparency_template(title: str, prompt: str, bg: str) -> tuple[str, str]:
    css = f"html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; }} canvas {{ display: block; }}"
    body = f'<div style="position:fixed;top:10px;left:10px;padding:6px 10px;background:#0009;color:#fff;font:14px system-ui;border-radius:6px">{title}</div>'
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 2.4, 8.5);
    camera.lookAt(0, 0.5, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.0));
    const dir = new THREE.DirectionalLight(0xffffff, 1.4);
    dir.position.set(5, 8, 6);
    scene.add(dir);

    const bgCanvas = document.createElement('canvas');
    bgCanvas.width = 256;
    bgCanvas.height = 256;
    const ctx = bgCanvas.getContext('2d');
    for (let y = 0; y < 8; y++) {{
      for (let x = 0; x < 8; x++) {{
        ctx.fillStyle = (x + y) % 2 === 0 ? '#1e293b' : '#334155';
        ctx.fillRect(x * 32, y * 32, 32, 32);
      }}
    }}
    const bgTex = new THREE.CanvasTexture(bgCanvas);
    const backdrop = new THREE.Mesh(
      new THREE.PlaneGeometry(18, 12),
      new THREE.MeshBasicMaterial({{ map: bgTex }})
    );
    backdrop.position.set(0, 0.5, -4);
    scene.add(backdrop);

    const core = new THREE.Mesh(
      new THREE.BoxGeometry(1.4, 1.4, 1.4),
      new THREE.MeshStandardMaterial({{ color: 0xf97316, roughness: 0.35 }})
    );
    core.position.set(0, 0.5, 0);
    core.renderOrder = 1;
    scene.add(core);

    const pCount = 180;
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {{
      pPos[i * 3] = (Math.random() - 0.5) * 7;
      pPos[i * 3 + 1] = (Math.random() - 0.5) * 4 + 0.5;
      pPos[i * 3 + 2] = -2.2 + Math.random() * 2.5;
    }}
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const particles = new THREE.Points(
      pGeo,
      new THREE.PointsMaterial({{ color: 0xfef08a, size: 0.14, transparent: true, opacity: 0.9, depthWrite: false }})
    );
    particles.renderOrder = 2;
    scene.add(particles);

    const shells = [
      {{ r: 1.5, z: 0.8, col: 0x38bdf8, op: 0.38, order: 3 }},
      {{ r: 2.0, z: 1.6, col: 0xc084fc, op: 0.32, order: 4 }}
    ].map((cfg) => {{
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(cfg.r, 28, 20),
        new THREE.MeshStandardMaterial({{
          color: cfg.col, transparent: true, opacity: cfg.op, depthWrite: false, roughness: 0.15
        }})
      );
      m.position.set(0, 0.5, cfg.z);
      m.renderOrder = cfg.order;
      scene.add(m);
      return m;
    }});

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const t = clock.getElapsedTime();
      core.rotation.set(t * 0.6, t * 0.9, 0);
      particles.rotation.y = t * 0.2;
      shells[0].position.x = Math.sin(t * 0.8) * 1.1;
      shells[1].position.x = -Math.sin(t * 0.8) * 1.1;
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def _particle_fountain_template(title: str, prompt: str, bg: str, base_col: tuple[float, float, float]) -> tuple[str, str]:
    css = f"""
    html, body {{ margin: 0; height: 100%; overflow: hidden; background: {bg}; font-family: system-ui, sans-serif; }}
    canvas {{ display: block; }}
    #hud {{ position: fixed; top: 12px; left: 12px; display: flex; gap: 10px; align-items: center;
      padding: 8px 12px; background: #0f172acc; color: #fff; border-radius: 8px; font-size: 14px; }}
    """
    body = '<div id="hud"><label>Rate: <input id="rate" type="range" min="0.2" max="2.0" step="0.1" value="1.0"></label><span id="rateVal">1.0x</span></div>'
    r, g, b = base_col
    js = f"""
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('{bg}');
    const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 4.5, 11);
    camera.lookAt(0, 2.2, 0);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 0.9));
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(24, 24),
      new THREE.MeshStandardMaterial({{ color: 0x1e293b, roughness: 0.9 }})
    );
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);

    const nozzle = new THREE.Mesh(
      new THREE.CylinderGeometry(0.45, 0.7, 0.8, 16),
      new THREE.MeshStandardMaterial({{ color: 0x64748b }})
    );
    nozzle.position.y = 0.4;
    scene.add(nozzle);

    const count = 600;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const vel = new Float32Array(count * 3);
    const life = new Float32Array(count);

    function resetParticle(i) {{
      positions[i * 3] = (Math.random() - 0.5) * 0.25;
      positions[i * 3 + 1] = 0.85;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 0.25;
      const angle = Math.random() * Math.PI * 2;
      const spread = 0.6 + Math.random() * 1.4;
      vel[i * 3] = Math.cos(angle) * spread;
      vel[i * 3 + 1] = 5.5 + Math.random() * 3.5;
      vel[i * 3 + 2] = Math.sin(angle) * spread;
      life[i] = Math.random() * 1.5;
    }}
    for (let i = 0; i < count; i++) resetParticle(i);

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const points = new THREE.Points(
      geo,
      new THREE.PointsMaterial({{ size: 0.2, vertexColors: true, transparent: true, opacity: 0.9 }})
    );
    scene.add(points);

    const rateInput = document.getElementById('rate');
    const rateVal = document.getElementById('rateVal');
    let rate = 1.0;
    rateInput.addEventListener('input', () => {{
      rate = parseFloat(rateInput.value);
      rateVal.textContent = `${{rate.toFixed(1)}}x`;
    }});

    const clock = new THREE.Clock();
    renderer.setAnimationLoop(() => {{
      const dt = Math.min(clock.getDelta(), 0.05) * rate;
      for (let i = 0; i < count; i++) {{
        vel[i * 3 + 1] -= 9.8 * dt;
        positions[i * 3] += vel[i * 3] * dt;
        positions[i * 3 + 1] += vel[i * 3 + 1] * dt;
        positions[i * 3 + 2] += vel[i * 3 + 2] * dt;
        life[i] += dt;
        if (positions[i * 3 + 1] <= 0.05) resetParticle(i);
        const fade = Math.max(0.2, 1.0 - life[i] * 0.45);
        colors[i * 3] = Math.min(1, {r} * fade + 0.15);
        colors[i * 3 + 1] = Math.min(1, {g} * fade);
        colors[i * 3 + 2] = Math.min(1, {b} + (1 - fade) * 0.4);
      }}
      geo.attributes.position.needsUpdate = true;
      geo.attributes.color.needsUpdate = true;
      renderer.render(scene, camera);
    }});

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    """
    return prompt, _doc(title, css, body, js)


def generate_new_examples() -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    # 1. Orthographic isometric scenes (3)
    examples.append(_ortho_city_template(
        "Isometric Harbor Port",
        "Create a standalone Three.js index.html showing a colorful low-poly harbor port from an orthographic isometric camera. Include roads, ten varied warehouses, moving cargo trucks, lighting, an animation loop, and responsive resize handling. Use no external assets.",
        "#0f172a", "#1e3a5f", "#334155", ["0xf97316", "0x38bdf8", "0xfacc15", "0x34d399", "0xf43f5e"], "#ef4444", 0
    ))
    examples.append(_ortho_city_template(
        "Isometric Train Depot",
        "Create a standalone Three.js index.html showing a stylized low-poly rail depot from an orthographic isometric camera. Include lanes, ten varied depot sheds, moving rail shuttles, lighting, an animation loop, and responsive resize handling. Use no external assets.",
        "#1e293b", "#3f6212", "#475569", ["0x60a5fa", "0xfb923c", "0xa78bfa", "0x4ade80", "0xf472b6"], "#22d3ee", 1
    ))
    examples.append(_ortho_city_template(
        "Isometric Campus Quad",
        "Create a standalone Three.js index.html showing a colorful campus quad from an orthographic isometric camera. Include walkways, ten varied academic halls, moving campus shuttles, lighting, an animation loop, and responsive resize handling. Use no external assets.",
        "#172554", "#166534", "#64748b", ["0xf59e0b", "0xec4899", "0x14b8a6", "0x818cf8", "0xf87171"], "#38bdf8", 2
    ))

    # 2. Real-time shadows (3)
    examples.append(_shadow_scene_template(
        "Sundial Plaza Shadows",
        "Create a standalone Three.js index.html demonstrating real-time shadows in a sundial plaza. Configure renderer shadow maps, a shadow-casting directional light, five cast-shadow sculptures, a receive-shadow ground, animated movement, visible lighting contrast, and resize handling.",
        "#0f172a", "#cbd5e1", "#f43f5e"
    ))
    examples.append(_shadow_scene_template(
        "Kinetic Sculpture Garden",
        "Create a standalone Three.js index.html demonstrating real-time shadows in a kinetic sculpture garden. Enable shadowMap, add a moving shadow-casting directional light, five cast-shadow meshes, a receive-shadow terrace, animation, and responsive resize handling.",
        "#1e1b4b", "#e2e8f0", "#fb923c"
    ))
    examples.append(_shadow_scene_template(
        "Windmill Yard Shadows",
        "Create a standalone Three.js index.html demonstrating real-time shadows in a windmill yard. Configure WebGLRenderer shadowMap, a directional light with castShadow, five animated cast-shadow objects, a receive-shadow floor, and resize handling.",
        "#111827", "#d6d3d1", "#10b981"
    ))

    # 3. Raycast hover/click object picking with HUD + reset (3)
    examples.append(_object_picker_template(
        "Gem Collector",
        "Create a standalone interactive Three.js index.html with six colored 3D crystals. Raycast on pointer hover to highlight one crystal and on click remove it, update an HTML score display, and provide a reset button. Handle correct pointer coordinates and resize.",
        "#0f172a", "new THREE.OctahedronGeometry(0.65)"
    ))
    examples.append(_object_picker_template(
        "Lantern Testbench",
        "Create a standalone interactive Three.js index.html with six colored 3D lanterns. Use raycasting on pointer hover to highlight a lantern and on click remove it, update an HTML score HUD, include a reset button, and handle resize.",
        "#1e1b4b", "new THREE.CylinderGeometry(0.45, 0.55, 1.1, 12)"
    ))
    examples.append(_object_picker_template(
        "Artifact Pedestals",
        "Create a standalone interactive Three.js index.html with six colored 3D artifacts. Raycast on pointer hover to highlight one target and on click remove it, update an HTML score display, include a reset button, and handle resize.",
        "#172554", "new THREE.DodecahedronGeometry(0.62)"
    ))

    # 4. Raycast drag-plane + grid snap + reset (3)
    examples.append(_drag_plane_template(
        "Warehouse Crate Planner",
        "Create a standalone interactive Three.js index.html where the user drags colored crates across a grid floor to organize a warehouse. Use raycasting and a drag plane, highlight the selected crate, snap released crates to the grid, prevent text selection, include a reset button, and handle resize.",
        "#0f172a", ["0xf43f5e", "0x38bdf8", "0xfbbf24", "0x34d399", "0xc084fc"]
    ))
    examples.append(_drag_plane_template(
        "Studio Stage Layout",
        "Create a standalone interactive Three.js index.html where the user drags colored stage props across a grid floor. Use raycasting with a drag plane, highlight the active prop, snap to the grid on release, prevent text selection, provide a reset button, and handle resize.",
        "#1e1b4b", ["0xf97316", "0x22d3ee", "0xa3e635", "0xe879f9", "0xfacc15"]
    ))
    examples.append(_drag_plane_template(
        "Patio Planter Arranger",
        "Create a standalone interactive Three.js index.html where the user drags colored planters across a stone grid floor. Use raycasting and a drag plane, highlight the selected planter, snap released planters to the grid, prevent pointer text selection, include a reset button, and handle resize.",
        "#0c4a6e", ["0x4ade80", "0xfb7185", "0xfbbf24", "0x60a5fa", "0xc084fc"]
    ))

    # 5. Pointer-lock first-person + WASD + room bounds (3)
    examples.append(_pointer_lock_template(
        "Botanical Conservatory",
        "Create a standalone Three.js first-person botanical conservatory with pointer-lock mouse look and WASD movement. Include a click-to-start overlay, floor, walls, colorful exhibits, movement constrained inside the room, lighting, an animation loop, and resize handling.",
        "#0f172a", "#334155", "#1e293b"
    ))
    examples.append(_pointer_lock_template(
        "Space Station Corridor",
        "Create a standalone Three.js first-person space station hall with pointer-lock mouse look and WASD movement. Include a click-to-start overlay, floor, walls, colorful consoles, room boundary clamping, lighting, an animation loop, and resize handling.",
        "#090d1a", "#3b4252", "#1f2937"
    ))
    examples.append(_pointer_lock_template(
        "Ancient Temple Hall",
        "Create a standalone Three.js first-person temple hall with pointer-lock mouse look and WASD movement. Include a click-to-start overlay, floor, walls, colorful artifacts, movement constrained inside the room, lighting, animation, and resize handling.",
        "#1c1917", "#57534e", "#292524"
    ))

    # 6. Keyboard vehicles + multi-camera modes (1/2/3) + HUD (3)
    examples.append(_camera_modes_template(
        "Lunar Rover Course",
        "Create a standalone Three.js lunar rover playground where arrow keys drive a rover with delta time. Number keys 1, 2, and 3 switch between chase, hood, and fixed overhead cameras; show the active camera in a HUD; smoothly update chase movement, keep the rover inside a marked area, animate continuously, and handle resize.",
        "#0f172a", "#38bdf8"
    ))
    examples.append(_camera_modes_template(
        "Hovercraft Proving Ground",
        "Create a standalone Three.js hovercraft playground where arrow keys drive a craft with delta time. Keys 1, 2, and 3 switch between chase, hood, and fixed overhead cameras; show the active camera in a HUD; keep the craft inside a bounded area, animate continuously, and handle resize.",
        "#1e1b4b", "#f97316"
    ))
    examples.append(_camera_modes_template(
        "Forklift Yard",
        "Create a standalone Three.js forklift yard where arrow keys drive a forklift with delta time. Number keys 1, 2, and 3 switch between chase, hood, and fixed overhead cameras; display the active camera in a HUD; keep the forklift bounded, animate continuously, and handle resize.",
        "#172554", "#facc15"
    ))

    # 7. Keyboard checkpoint racing with momentum + HUD (2)
    examples.append(_checkpoint_racer_template(
        "Harbor Buoy Slalom",
        "Create a standalone Three.js top-down checkpoint boat racer. Arrow keys steer and accelerate a boat with simple momentum; checkpoint gates must be crossed in order, the current gate and lap time appear in a HUD, and the camera follows the boat. Include resize handling.",
        "#0c4a6e", "#f97316"
    ))
    examples.append(_checkpoint_racer_template(
        "Canyon Gate Rally",
        "Create a standalone Three.js top-down checkpoint buggy racer. Arrow keys steer and accelerate a buggy with momentum; checkpoint gates must be crossed in order, the current gate and lap time appear in a HUD, and the camera follows the buggy. Include resize handling.",
        "#1e1b4b", "#38bdf8"
    ))

    # 8. Mobile touch controls + WASD/arrows (3)
    examples.append(_touch_controls_template(
        "Drone Landing Pad",
        "Create a standalone Three.js mobile-friendly drone pad with a player capsule mesh. Implement visible HTML touch controls with a movement pad and separate left and right camera buttons, also support WASD and arrow keys, normalize diagonal movement, use delta time, prevent page scrolling during touch input, and handle resize.",
        "#0f172a", "#38bdf8"
    ))
    examples.append(_touch_controls_template(
        "Mars Rover Arena",
        "Create a standalone Three.js mobile-friendly rover arena with a player capsule mesh. Provide visible HTML touch controls with a movement pad and separate left and right camera buttons, support WASD and arrow keys, normalize diagonal movement, use delta time, prevent scrolling during touch input, and handle resize.",
        "#1c1917", "#f97316"
    ))
    examples.append(_touch_controls_template(
        "Submersible Bay",
        "Create a standalone Three.js mobile-friendly submersible arena with a player capsule mesh. Implement visible HTML touch controls with a movement pad and separate left and right camera buttons, support WASD and arrow keys, normalize diagonal movement, use delta time, prevent touch scrolling, and handle resize.",
        "#082f49", "#22d3ee"
    ))

    # 9. Sequence-memory / pattern games with HUD (3)
    examples.append(_sequence_memory_template(
        "Beacon Sequence Memory",
        "Create a standalone Three.js sequence-memory mini-game with four large colored 3D beacon pads. Flash an increasing random sequence, accept raycast clicks only during the input phase, replay the sequence after each success, show round and status in a HUD, provide restart behavior after an error, animate pad feedback, and handle resize.",
        "#0f172a"
    ))
    examples.append(_sequence_memory_template(
        "Chime Tower Memory",
        "Create a standalone Three.js pattern-memory mini-game with four colored 3D chime pads. Flash a growing random sequence, accept raycast clicks only during the input phase, replay after each success, display round and status in a HUD, provide restart after an error, animate pad feedback, and handle resize.",
        "#1e1b4b"
    ))
    examples.append(_sequence_memory_template(
        "Vault Switch Memory",
        "Create a standalone Three.js sequence-memory mini-game with four colored 3D vault pads. Flash an increasing random sequence, accept raycast clicks only during the input phase, show round and status in a HUD, include restart behavior after an error, animate pad feedback, and handle resize.",
        "#172554"
    ))

    # 10. Lane / turret defense with HUD (2)
    examples.append(_tower_defense_template(
        "Canal Barge Defense",
        "Create a standalone Three.js lane-defense mini-game. Barges periodically move along a visible segmented path toward a base; clicking marked build spots places turrets; turrets rotate, acquire nearby targets, and fire visible projectiles; update gold, lives, wave, and score in a HUD; include win or loss feedback and resize handling.",
        "#0f172a", "#ef4444"
    ))
    examples.append(_tower_defense_template(
        "Canyon Convoy Defense",
        "Create a standalone Three.js lane-defense mini-game. Drones move along a visible segmented path toward a base; clicking green build pads places turrets; turrets rotate, acquire nearby drones, and fire visible projectiles; update gold, lives, wave, and score in a HUD; include win or loss feedback and resize handling.",
        "#1e1b4b", "#f43f5e"
    ))

    # 11. Multi-room tours with HTML labels + pause/resume (2)
    examples.append(_multi_room_tour_template(
        "Aquarium Wing Tour",
        "Create a standalone Three.js index.html showing an aquarium wing with three exhibit rooms connected by doorways. Add sculptures made from primitive geometry, room labels using HTML overlays, warm and cool lighting zones, an automatic camera tour between exhibits, pause and resume controls, and responsive resize handling. Use no external assets.",
        "#0c4a6e", ("Coral Atrium", "Deep Reef Hall", "Kelp Gallery")
    ))
    examples.append(_multi_room_tour_template(
        "Observatory Wing Tour",
        "Create a standalone Three.js index.html showing an observatory with three exhibit rooms connected by doorways. Add primitive geometry sculptures, room labels using HTML overlays, warm and cool lighting zones, an automatic camera tour, pause and resume controls, and responsive resize handling. Use no external assets.",
        "#0f172a", ("Solar Room", "Nebula Hall", "Comet Vault")
    ))

    # 12. Transparency, blending, depthWrite, renderOrder + particles (2)
    examples.append(_transparency_template(
        "Crystal Prism Showcase",
        "Create a standalone Three.js index.html demonstrating transparency and blending with overlapping glass-like spheres, an opaque reference cube, a patterned procedural background, and particles visible through the transparent surfaces. Configure opacity, depthWrite, and renderOrder to minimize artifacts; animate the objects and handle resize.",
        "#0f172a"
    ))
    examples.append(_transparency_template(
        "Stained Glass Lantern",
        "Create a standalone Three.js index.html demonstrating transparency and blending with overlapping tinted glass shells, an opaque center object, a procedural patterned backdrop, and particles visible through the transparent surfaces. Configure opacity, depth behavior, and renderOrder; animate and handle resize.",
        "#1e1b4b"
    ))

    # 13. Particle fountains / BufferGeometry Points + slider (2)
    examples.append(_particle_fountain_template(
        "Lava Geyser Simulation",
        "Create a standalone Three.js particle geyser simulation using BufferGeometry points. Emit many particles from a nozzle with randomized velocity, apply gravity, recycle particles when they hit the ground, vary color over lifetime, provide an HTML emission-rate slider, use delta time, and handle resize.",
        "#0f172a", (1.0, 0.45, 0.1)
    ))
    examples.append(_particle_fountain_template(
        "Sparkler Fountain Simulation",
        "Create a standalone Three.js particle fountain simulation using BufferGeometry points. Emit many particles from a nozzle with randomized velocity, apply gravity, recycle particles at the ground, vary color over lifetime, provide an HTML emission-rate slider, use delta time, and handle resize.",
        "#1e1b4b", (0.25, 0.85, 1.0)
    ))

    return examples


def make_record(prompt: str, html: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": html},
        ]
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    bench = json.loads((root / "src/smollm2_lora/threejs_benchmark.json").read_text(encoding="utf-8"))
    bench_prompts = {t["prompt"].strip().lower() for t in bench["tasks"]}

    tokenizer = AutoTokenizer.from_pretrained(str(root / "outputs/noover-r32-9"))
    scorer = BrowserRewardScorer(timeout_ms=8000, settle_ms=250)

    new_pairs = generate_new_examples()
    verified_new: list[dict] = []
    try:
        for i, (prompt, html) in enumerate(new_pairs):
            assert prompt.strip().lower() not in bench_prompts, f"Benchmark overlap at {i}"
            res = scorer.score(html, prompt)
            rec = make_record(prompt, html)
            tok_len = len(tokenizer.apply_chat_template(rec["messages"], tokenize=True))
            asst_len = len(tokenizer.encode(html))
            ok = sample_passes(res) and res.reward >= 0.75 and asst_len <= 1950
            if not ok:
                raise RuntimeError(
                    f"New example {i} FAILED: reward={res.reward}, js={javascript_correctness_reward(res)}, "
                    f"vis={res.visual}, req={res.requirements}, qual={res.quality}, asst_toks={asst_len}, tot_toks={tok_len}, errs={res.errors}"
                )
            verified_new.append(rec)
            print(f"[OK] {i+1:02d}/{len(new_pairs)} asst={asst_len:4d} tot={tok_len:4d} rew={res.reward:.3f} | {prompt[:60]}")
    finally:
        scorer.close()

    additions_path = root / "data/verified_sft_additions_v2.jsonl"
    additions_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in verified_new) + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {len(verified_new)} verified new records to {additions_path}")

    # Load existing verified base + existing corrections
    base_recs = [
        json.loads(line)
        for line in (root / "data/verified_sft_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corr_recs = [
        json.loads(line)
        for line in (root / "data/train-three-r32-v59-b4-corrections.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Combine: 1x base verified (131) + 2x corrections (48) + 2x new additions (68) = 247 records
    # Ensures balanced representation of all modern, clean, multi-requirement Three.js patterns
    # while retaining full replay of the original verified_sft_train.jsonl.
    combined = base_recs + corr_recs + corr_recs + verified_new + verified_new
    out_path = root / "data/verified_sft_train_v2.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in combined) + "\n",
        encoding="utf-8",
    )
    tok_lens = [len(tokenizer.apply_chat_template(r["messages"], tokenize=True)) for r in combined]
    print(
        f"Wrote {len(combined)} total records to {out_path} "
        f"(tokens: min={min(tok_lens)}, med={sorted(tok_lens)[len(tok_lens)//2]}, max={max(tok_lens)})"
    )


if __name__ == "__main__":
    main()
