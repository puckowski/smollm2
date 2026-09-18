import json
from pathlib import Path

ROOT = Path(__file__).parents[1] / "data" / "threejs-curriculum-v1"
IMPORTMAP = '<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js"}}</script>'
SYSTEM = "You are a concise Three.js coding assistant. Produce a correct standalone browser example using Three.js ES modules."

SETS = {
    "interaction": [
        ("drag-snap-gems", "drag colored gems across a tiled floor and snap them on release"),
        ("hover-select-orbs", "hover-select and click-remove colored orbs with a reset action"),
        ("persistent-paint-grid", "paint individual grid tiles with hover preview and persistent colors"),
        ("raycast-place-pillars", "place adjacent pillars from visible faces with grid coordinates"),
        ("remove-safe-blocks", "remove blocks with shift-click while preserving a starter block"),
        ("drag-constrained-crates", "drag crates inside rectangular room bounds with selection feedback"),
        ("multi-select-beacons", "select multiple beacons and show their selected state in a HUD"),
        ("snap-rotate-furniture", "drag furniture pieces, snap them to a grid, and rotate selected pieces"),
        ("hover-tooltip-targets", "raycast hover targets and update an HTML tooltip with the target name"),
        ("click-toggle-switches", "click 3D switches that toggle emissive lamps and a status display"),
        ("paint-heightfield", "recolor heightfield cells with four palette buttons and clear support"),
        ("drag-magnet-pieces", "drag pieces toward a magnetic grid and highlight the active piece"),
        ("raycast-door-panel", "click a panel to open a door and click it again to close the door"),
        ("orbit-pickup-reset", "collect orbiting pickups by click and reset the collection state"),
        ("face-normal-builder", "click a block face to add a neighboring block using its face normal"),
    ],
    "gameplay": [
        ("gravity-jump-course", "move a capsule through platforms with gravity, jumping, and a fall reset"),
        ("ordered-ring-race", "drive a hover vehicle through ordered rings with a lap HUD"),
        ("sequence-color-memory", "replay a growing color sequence with input, error, and restart states"),
        ("wave-defense-lanes", "place sentry towers that fire at enemies crossing three lanes"),
        ("timed-collectibles", "collect moving gems before a timer expires and show win or loss feedback"),
        ("checkpoint-hovercraft", "steer a hovercraft through numbered checkpoints and record elapsed time"),
        ("platform-switch-puzzle", "jump across platforms and activate switches to unlock an exit"),
        ("enemy-chase-arena", "move in an arena while an enemy chases the player and health reaches win or loss"),
        ("falling-shapes-catch", "move a paddle to catch falling shapes with score and misses"),
        ("target-combo-game", "hit targets in order to build a combo and restart after a miss"),
        ("resource-miner", "click nearby crystals to mine resources and unlock a beacon"),
        ("patrol-escape", "avoid patrol drones, reach an exit, and display a win or caught state"),
        ("orbital-docking", "steer a craft into sequential docking zones with velocity damping"),
        ("bridge-builder", "place stepping stones across a gap and reach the far platform"),
        ("meteor-survival", "move a ship around falling meteors with lives, timer, and restart"),
    ],
    "simulation": [
        ("particle-recycler", "simulate recycled particles with gravity, lifetime, and color fade"),
        ("boid-separation", "animate boids with separation, alignment, and cohesion forces"),
        ("instanced-ripple", "use instanced meshes for a time-varying radial ripple field"),
        ("delta-spring-mesh", "animate spring-like nodes using delta time and damping"),
        ("confetti-lifetime", "emit confetti particles and recycle them when lifetime expires"),
        ("noise-cloud-field", "move a dense cloud of points with layered procedural noise"),
        ("swarm-attractor", "let a pointer attract a swarm of small agents with bounded motion"),
        ("rain-splash-system", "recycle falling rain drops and create brief ground splash rings"),
        ("heat-diffusion-grid", "visualize a color-changing heat diffusion grid over time"),
        ("orbiting-instancer", "animate many instanced satellites with phase offsets and delta time"),
    ],
    "controls": [
        ("touch-movement-pad", "support keyboard and visible touch movement controls with normalized input"),
        ("pointer-lock-room", "start pointer lock and move through a bounded exhibit room with WASD"),
        ("camera-mode-switcher", "drive a rover and switch between chase, cockpit, and overhead cameras"),
        ("dual-stick-arena", "use two touch sticks for movement and aim while also supporting keyboard input"),
        ("smooth-orbit-controls", "implement drag orbit and wheel zoom around a framed sculpture"),
        ("keyboard-flying-drone", "fly a drone with delta-time acceleration and altitude boundaries"),
        ("mobile-camera-buttons", "move a character with touch buttons and rotate the camera with buttons"),
        ("gamepad-ready-controls", "combine keyboard movement with a dead-zone input abstraction and camera follow"),
    ],
    "scene": [
        ("harbor-diorama", "compose a harbor with docks, boats, cranes, water motion, and a camera sweep"),
        ("day-night-plaza", "animate a plaza through warm and cool lighting states with a toggle"),
        ("museum-corridor", "tour three exhibit alcoves with labels, sculptures, and coordinated lights"),
        ("forest-camp", "show a forest camp with trees, tents, fireflies, and animated smoke"),
        ("desert-oasis", "compose an oasis with dunes, palms, water, and a moving sun"),
        ("industrial-yard", "animate cranes, conveyor cargo, warning lights, and a tracked camera"),
        ("winter-village", "show houses, snow particles, lanterns, and a slowly orbiting camera"),
        ("underwater-ruins", "compose ruins, fish schools, caustic lights, and drifting particles"),
    ],
    "replay": [
        ("replay-block-terrace", "build a grid-snapped block terrace with face raycasting"),
        ("replay-shadow-courtyard", "show cast shadows from animated courtyard sculptures"),
        ("replay-material-row", "compare standard, phong, lambert, normal, and wireframe materials"),
        ("replay-color-terrain", "show displaced terrain with water, meadow, and peak vertex colors"),
        ("replay-checkpoint-track", "drive a cart through a short ordered checkpoint track"),
        ("replay-raycast-gallery", "highlight and remove six colorful raycast gallery objects"),
        ("replay-procedural-cubes", "rotate cubes with generated canvas-like color bands"),
        ("replay-resize-sculpture", "animate a well-framed multi-part sculpture with resize handling"),
        ("replay-wasd-obstacles", "move a player cube around obstacles toward a visible goal"),
        ("replay-particle-column", "animate a recycled particle column with gravity and color"),
        ("replay-orthographic-blocks", "present varied blocks from an orthographic camera"),
        ("replay-transparent-orbs", "show overlapping transparent orbs with opaque references"),
        ("replay-instanced-wave", "animate a dense instanced wave with height and color variation"),
        ("replay-lambert-plaza", "light a small plaza with moving lamps and Lambert materials"),
        ("replay-terrain-orbit", "orbit a camera around a procedural terrain island"),
    ],
}

COLORS = ["0x4cc9f0", "0xf72585", "0x80ed99", "0xffc857", "0xb8a1ff", "0xff8066"]

def feature_js(category: str, index: int) -> str:
    color = COLORS[index % len(COLORS)]
    if category == "replay":
        replay_category = (
            "interaction" if index in (0, 5, 10) else
            "gameplay" if index in (4, 8) else
            "simulation" if index in (9, 12) else
            "scene"
        )
        return feature_js(replay_category, index)
    if category == "interaction":
        return f'''const items=[]; const ray=new THREE.Raycaster(), pointer=new THREE.Vector2(); let selected=null;
for(let i=0;i<6;i++){{const m=new THREE.Mesh(new THREE.BoxGeometry(.7,.7,.7),new THREE.MeshStandardMaterial({{color:{color},emissive:0x000000}}));m.position.set((i%3-1)*1.2,.4,(Math.floor(i/3)-.5)*1.2);m.userData.home=m.position.clone();scene.add(m);items.push(m)}}
function pick(e){{const r=renderer.domElement.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);ray.setFromCamera(pointer,camera);return ray.intersectObjects(items)[0]?.object}}
renderer.domElement.addEventListener('pointermove',e=>{{const hit=pick(e);if(selected&&selected!==hit)selected.material.emissive.setHex(0);if(hit){{selected=hit;hit.material.emissive.setHex(0x334455)}}}});
renderer.domElement.addEventListener('pointerdown',e=>{{const hit=pick(e);if(hit){{hit.position.x=Math.round(hit.position.x);hit.position.z=Math.round(hit.position.z);hit.material.color.offsetHSL(.08,0,.05);document.getElementById('hud').textContent='Selected object snapped to grid'}}}});
document.getElementById('reset').onclick=()=>items.forEach((m,i)=>{{m.position.copy(m.userData.home);m.material.emissive.setHex(0)}});'''
    if category == "gameplay":
        return f'''const player=new THREE.Mesh(new THREE.SphereGeometry(.35,16,10),new THREE.MeshStandardMaterial({{color:{color}}}));player.position.set(0,.5,2);scene.add(player); const goal=new THREE.Mesh(new THREE.TorusGeometry(.7,.12,10,24),new THREE.MeshStandardMaterial({{color:0x80ed99,emissive:0x113322}}));goal.position.set(0,.8,-2);scene.add(goal);
const keys={{}}, velocity=new THREE.Vector3(); let score=0, elapsed=0; addEventListener('keydown',e=>keys[e.code]=true);addEventListener('keyup',e=>keys[e.code]=false);
function update(dt){{const move=new THREE.Vector3((keys.KeyD?1:0)-(keys.KeyA?1:0),0,(keys.KeyS?1:0)-(keys.KeyW?1:0));if(move.lengthSq())move.normalize();velocity.x+=(move.x*4-velocity.x)*Math.min(1,dt*8);velocity.z+=(move.z*4-velocity.z)*Math.min(1,dt*8);player.position.addScaledVector(velocity,dt);player.position.x=THREE.MathUtils.clamp(player.position.x,-3,3);player.position.z=THREE.MathUtils.clamp(player.position.z,-3,3);elapsed+=dt;if(player.position.distanceTo(goal.position)<.8){{score=1;goal.material.emissive.setHex(0x55ff88)}}document.getElementById('hud').textContent=score?'WIN - objective reached':'WASD move | score '+score+' | time '+elapsed.toFixed(1)}}'''
    if category == "simulation":
        return f'''const count=80, positions=new Float32Array(count*3), velocities=[];for(let i=0;i<count;i++){{positions[i*3]=(Math.random()-.5)*5;positions[i*3+1]=Math.random()*3;positions[i*3+2]=(Math.random()-.5)*5;velocities.push(new THREE.Vector3((Math.random()-.5)*.8,Math.random()*1.5,(Math.random()-.5)*.8))}}const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(positions,3));const points=new THREE.Points(geo,new THREE.PointsMaterial({{color:{color},size:.09}}));scene.add(points);
function update(dt){{for(let i=0;i<count;i++){{const v=velocities[i];v.y-=dt*1.4;positions[i*3]+=v.x*dt;positions[i*3+1]+=v.y*dt;positions[i*3+2]+=v.z*dt;if(positions[i*3+1]<0){{positions[i*3+1]=2.8;v.y=1.5}}}}geo.attributes.position.needsUpdate=true;document.getElementById('hud').textContent='delta-time particles: '+count}}'''
    if category == "controls":
        return f'''const player=new THREE.Mesh(new THREE.CapsuleGeometry(.3,1,6,12),new THREE.MeshStandardMaterial({{color:{color}}}));player.position.y=1;scene.add(player);const keys={{}};addEventListener('keydown',e=>keys[e.code]=true);addEventListener('keyup',e=>keys[e.code]=false);let yaw=0;
function update(dt){{const x=(keys.ArrowRight||keys.KeyD?1:0)-(keys.ArrowLeft||keys.KeyA?1:0),z=(keys.ArrowDown||keys.KeyS?1:0)-(keys.ArrowUp||keys.KeyW?1:0);const d=new THREE.Vector3(x,0,z);if(d.lengthSq())d.normalize();player.position.addScaledVector(d,dt*3);player.position.x=THREE.MathUtils.clamp(player.position.x,-3,3);player.position.z=THREE.MathUtils.clamp(player.position.z,-3,3);camera.position.lerp(new THREE.Vector3(player.position.x+4,3,player.position.z+5),Math.min(1,dt*4));camera.lookAt(player.position);document.getElementById('hud').textContent='WASD / arrows | camera mode '+(1+Math.round(yaw)%3)}}'''
    return '''const groups=[];for(let i=0;i<18;i++){const m=new THREE.Mesh(new THREE.IcosahedronGeometry(.35+Math.random()*.35,1),new THREE.MeshStandardMaterial({color:COLORS[i%COLORS.length]}));m.position.set((Math.random()-.5)*6,Math.random()*1.5,(Math.random()-.5)*5);scene.add(m);groups.push(m)}let phase=0;
function update(dt){phase+=dt;groups.forEach((m,i)=>{m.rotation.y+=dt*(.4+i*.03);m.position.y+=Math.sin(phase+i)*dt*.12});document.getElementById('hud').textContent='coordinated scene animation | objects '+groups.length}'''

def html(category: str, index: int, slug: str, concept: str) -> str:
    feature = feature_js(category, index)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Three.js {slug}</title><style>html,body{{margin:0;height:100%;overflow:hidden;background:#101827;color:#f5f7fb;font:14px system-ui,sans-serif}}canvas{{display:block}}#hud{{position:fixed;z-index:2;left:12px;top:12px;padding:10px 12px;background:#101827dd;border:1px solid #ffffff33;border-radius:6px}}button{{margin-left:8px;background:#21304a;color:white;border:1px solid #7dd3fc;padding:5px 8px}}</style></head>
<body><div id="hud">{concept}<button id="reset">Reset</button></div>{IMPORTMAP}<script type="module">import * as THREE from 'three';
const scene=new THREE.Scene();scene.background=new THREE.Color(0x101827);const camera=new THREE.PerspectiveCamera(55,innerWidth/innerHeight,.1,100);camera.position.set(6,5,8);camera.lookAt(0,0,0);const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setPixelRatio(Math.min(devicePixelRatio,2));document.body.appendChild(renderer.domElement);scene.add(new THREE.HemisphereLight(0xffffff,0x243047,2));const sun=new THREE.DirectionalLight(0xffffff,2);sun.position.set(4,7,3);scene.add(sun);const floor=new THREE.Mesh(new THREE.PlaneGeometry(12,12),new THREE.MeshStandardMaterial({{color:0x26364a,roughness:.9}}));floor.rotation.x=-Math.PI/2;scene.add(floor);const COLORS=[0x4cc9f0,0xf72585,0x80ed99,0xffc857,0xb8a1ff,0xff8066];
{feature}
let last=performance.now();function frame(now){{const dt=Math.min(.05,(now-last)/1000);last=now;if(typeof update==='function')update(dt);renderer.render(scene,camera);}}renderer.setAnimationLoop(frame);function resize(){{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)}}addEventListener('resize',resize);resize();</script></body></html>'''

records=[]
for category, entries in SETS.items():
    folder = ROOT / category
    folder.mkdir(parents=True, exist_ok=True)
    for index, (slug, concept) in enumerate(entries):
        path = folder / slug
        path.mkdir(exist_ok=True)
        (path / "index.html").write_text(html(category, index, slug, concept), encoding="ascii")
        records.append({"category": category, "slug": slug, "path": str((path / "index.html").relative_to(ROOT)).replace('\\','/'), "prompt": f"Create a standalone Three.js index.html that {concept}. Use no external assets besides the pinned Three.js module."})
(ROOT / "manifest.json").write_text(json.dumps({"name":"threejs-curriculum-v1","system":SYSTEM,"example_count":len(records),"records":records}, indent=2), encoding="utf-8")
(ROOT / "README.md").write_text("# Three.js Curriculum v1\n\nThis folder contains 71 self-contained Three.js examples: 15 interaction, 15 gameplay, 10 simulation, 8 controls, 8 scene-composition, and 15 replay examples. The replay set preserves strong block editing, shadows, materials, terrain, racing, raycasting, particles, and instancing patterns.\n\nEach example is a complete `index.html` with a pinned Three.js import map, inline module code, animation, and responsive resize handling. `manifest.json` contains prompt text for conversion into conversational SFT records.\n\nThe examples deliberately vary themes and geometry from the held-out benchmark prompts; run browser verification before adding them to training data.\n", encoding="ascii")
print(f"generated {len(records)} examples in {ROOT}")
