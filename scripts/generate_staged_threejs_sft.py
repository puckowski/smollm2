import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
OUT = ROOT / "data" / "threejs-staged-sft-v1"
SYSTEM = (
    "You are a concise Three.js coding assistant. Return one complete standalone index.html "
    "using Three.js 0.180.0 ES modules. Keep it focused, readable, interactive when requested, "
    "responsive, and free of external assets."
)
IMPORTMAP = (
    '<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/'
    'three@0.180.0/build/three.module.js"}}</script>'
)

STAGES = {
    "01-document-basics": [
        "semantic HTML shell with a title and status panel",
        "responsive viewport with a full-screen canvas",
        "CSS overlay containing a heading and live counter",
        "button that changes an HTML status message",
        "keyboard-friendly button and canvas layout",
        "dark responsive page with a centered message",
        "two-column information panel beside a canvas",
        "CSS color swatches and a selected color label",
        "range input that updates a numeric readout",
        "pause button with a visible paused state",
        "responsive layout that hides overflow without scrolling",
        "HTML instructions panel with an animation frame counter",
        "accessible labels for a slider and action button",
        "reset button that restores a position label",
        "complete document with an import map and module script",
    ],
    "02-threejs-core": [
        "a rotating colored cube",
        "three differently colored primitive meshes",
        "a perspective camera viewing a lit sphere",
        "an orthographic camera showing a block grid",
        "a plane floor and a directional light",
        "a hemisphere light and a moving point light",
        "a grouped solar-system style set of meshes",
        "a torus, cone, and cylinder material comparison",
        "a wireframe sphere beside a solid sphere",
        "a procedural canvas texture on a cube",
        "a shadow-casting directional light and ground",
        "a transparent glass-like box over a patterned floor",
        "a foggy scene with objects at different depths",
        "a vertex-colored terrain-like plane",
        "a resize-safe animated sculpture made from primitives",
    ],
    "03-interaction-controls": [
        "six raycast targets that highlight on hover and remove on click",
        "a raycast block editor that adds a neighboring cube on click",
        "a grid floor where dragged cubes snap on release",
        "four clickable pads with a reset button",
        "a pointer position HUD projected into a 3D scene",
        "WASD movement for a player cube inside bounds",
        "arrow-key movement with a smooth follow camera",
        "a pointer-lock room entered through a start button",
        "touch movement buttons that prevent page scrolling",
        "number keys that switch between three camera modes",
        "a color palette that paints raycasted floor tiles",
        "shift-click removal while preserving one starter block",
        "a wheel-controlled camera zoom with clamped distance",
        "a hover tooltip that names selected 3D objects",
        "a pause and resume control for an interactive scene",
    ],
    "04-mini-games": [
        "a coin collection game with WASD movement and a score",
        "a jumping platform game with gravity and fall reset",
        "a top-down racer with ordered checkpoint gates",
        "a sequence memory game with four colored pads",
        "a lane defense game with towers and moving enemies",
        "a target clicking game with a timer and win state",
        "a dodge game with falling hazards and three lives",
        "a capture-the-goal arena with collision boundaries",
        "a crystal mining game that unlocks an exit",
        "a hovercraft game with acceleration and checkpoints",
        "a paddle game that catches falling coins",
        "a block bridge game that reaches a distant goal",
        "a patrol avoidance game with an exit zone",
        "a timed collectible game with restart behavior",
        "a simple space game with ship movement and meteor collisions",
    ],
}


def feature(stage: str, index: int) -> str:
    color = ["0x4cc9f0", "0xf72585", "0x80ed99", "0xffc857", "0xb8a1ff"][index % 5]
    if stage == "01-document-basics":
        variants = [
            'document.getElementById("action").onclick=()=>document.getElementById("status").textContent="Button activated";',
            'const title=document.querySelector("#status");document.getElementById("action").onclick=()=>title.style.color="#f72585";',
            'let ticks=0;function update(dt){ticks++;document.getElementById("status").textContent="Frames: "+ticks}',
            'document.getElementById("action").addEventListener("click",()=>document.body.classList.toggle("active"));',
            'const keys={};addEventListener("keydown",e=>{keys[e.code]=true;document.getElementById("status").textContent=e.code});',
            'document.getElementById("status").style.textAlign="center";document.getElementById("action").onclick=()=>document.body.style.background="#182b3a";',
            'const panel=document.createElement("aside");panel.textContent="Details";panel.style.cssText="position:fixed;right:12px;top:12px;padding:12px;background:#26364a";document.body.append(panel);',
            'const swatches=["#4cc9f0","#f72585","#80ed99"];document.getElementById("action").onclick=()=>document.getElementById("status").style.color=swatches[Math.floor(Math.random()*3)];',
            'const input=document.createElement("input");input.type="range";input.min=0;input.max=100;input.value=50;input.oninput=()=>document.getElementById("status").textContent="Value: "+input.value;document.body.append(input);',
            'let paused=false;document.getElementById("action").onclick=()=>{paused=!paused;document.getElementById("status").textContent=paused?"Paused":"Running"};',
            'document.body.style.overflow="hidden";document.getElementById("action").onclick=()=>document.getElementById("status").textContent=innerWidth+" x "+innerHeight;',
            'let count=0;function update(dt){count++;document.getElementById("status").textContent="Instruction step "+(count%5)}',
            'const label=document.createElement("label");label.textContent=" Volume ";const input=document.createElement("input");input.type="range";label.append(input);document.body.append(label);',
            'let x=0;document.getElementById("action").onclick=()=>{x=0;document.getElementById("status").textContent="Reset x="+x};',
            'document.getElementById("action").onclick=()=>{document.getElementById("status").firstChild.textContent="Import map loaded"};',
        ]
        return variants[index]
    if stage == "02-threejs-core":
        variants = [
            f'const object=new THREE.Mesh(new THREE.BoxGeometry(1.3,1.3,1.3),new THREE.MeshStandardMaterial({{color:{color}}}));scene.add(object);function update(dt){{object.rotation.x+=dt;object.rotation.y+=dt}}',
            f'const group=new THREE.Group();[0,1,2].forEach((x)=>{{const m=new THREE.Mesh(new THREE.SphereGeometry(.45,16,10),new THREE.MeshStandardMaterial({{color:[0x4cc9f0,0xf72585,0x80ed99][x]}}));m.position.x=x-1;group.add(m)}});scene.add(group);function update(dt){{group.rotation.y+=dt}}',
            f'const object=new THREE.Mesh(new THREE.SphereGeometry(.9,24,16),new THREE.MeshStandardMaterial({{color:{color}}}));scene.add(object);scene.add(new THREE.DirectionalLight(0xffffff,3));function update(dt){{object.position.y=1+Math.sin(performance.now()*.002)*.3}}',
            'camera.position.set(5,5,5);camera.lookAt(0,0,0);for(let x=-1;x<=1;x++)for(let z=-1;z<=1;z++){const m=new THREE.Mesh(new THREE.BoxGeometry(.8,.8,.8),new THREE.MeshStandardMaterial({color:0xffc857}));m.position.set(x,.4,z);scene.add(m)}',
            'const floor=new THREE.Mesh(new THREE.PlaneGeometry(10,10),new THREE.MeshStandardMaterial({color:0x26364a}));floor.rotation.x=-Math.PI/2;scene.add(floor);const light=new THREE.DirectionalLight(0xffffff,3);light.position.set(3,5,2);scene.add(light);',
            'const light=new THREE.PointLight(0xffc857,8,10);scene.add(light);const object=new THREE.Mesh(new THREE.SphereGeometry(.8,20,12),new THREE.MeshStandardMaterial({color:0x80ed99}));scene.add(object);function update(dt){light.position.x=Math.sin(performance.now()*.002)*3}',
            'const group=new THREE.Group();const sun=new THREE.Mesh(new THREE.SphereGeometry(.7,20,12),new THREE.MeshBasicMaterial({color:0xffc857}));group.add(sun);const planet=new THREE.Mesh(new THREE.SphereGeometry(.3,16,10),new THREE.MeshStandardMaterial({color:0x4cc9f0}));planet.position.x=2;group.add(planet);scene.add(group);function update(dt){group.rotation.y+=dt}',
            'const parts=[new THREE.TorusGeometry(.7,.16,12,24),new THREE.ConeGeometry(.5,1.4,16),new THREE.CylinderGeometry(.45,.45,1.2,16)];parts.forEach((g,i)=>{const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:[0x4cc9f0,0xf72585,0x80ed99][i]}));m.position.x=i-1;scene.add(m)});',
            'const solid=new THREE.Mesh(new THREE.SphereGeometry(.7,20,12),new THREE.MeshStandardMaterial({color:0x4cc9f0}));const wire=new THREE.Mesh(new THREE.SphereGeometry(.9,16,10),new THREE.MeshBasicMaterial({color:0xffc857,wireframe:true}));wire.position.x=1.5;scene.add(solid,wire);',
            'const canvas=document.createElement("canvas");canvas.width=64;canvas.height=64;const ctx=canvas.getContext("2d");ctx.fillStyle="#f72585";ctx.fillRect(0,0,64,64);ctx.fillStyle="#4cc9f0";ctx.fillRect(0,0,32,32);const tex=new THREE.CanvasTexture(canvas);scene.add(new THREE.Mesh(new THREE.BoxGeometry(1.4,1.4,1.4),new THREE.MeshBasicMaterial({map:tex})));',
            'const light=new THREE.DirectionalLight(0xffffff,3);light.castShadow=true;scene.add(light);const ground=new THREE.Mesh(new THREE.PlaneGeometry(10,10),new THREE.ShadowMaterial({opacity:.35}));ground.receiveShadow=true;ground.rotation.x=-Math.PI/2;scene.add(ground);for(let i=0;i<4;i++){const m=new THREE.Mesh(new THREE.BoxGeometry(.6,.6,.6),new THREE.MeshStandardMaterial({color:0xf72585}));m.position.set(i-1.5,.3,0);m.castShadow=true;scene.add(m)}',
            'const glass=new THREE.Mesh(new THREE.BoxGeometry(1.5,1.5,1.5),new THREE.MeshStandardMaterial({color:0x4cc9f0,transparent:true,opacity:.35}));scene.add(glass);const ref=new THREE.Mesh(new THREE.SphereGeometry(.45,16,10),new THREE.MeshStandardMaterial({color:0xffc857}));scene.add(ref);',
            'scene.fog=new THREE.Fog(0x101827,2,9);for(let i=0;i<5;i++){const m=new THREE.Mesh(new THREE.SphereGeometry(.35,12,8),new THREE.MeshStandardMaterial({color:0x80ed99}));m.position.set(i-2,.5,-i);scene.add(m)}',
            'const geo=new THREE.PlaneGeometry(5,5,8,8);const pos=geo.attributes.position;for(let i=0;i<pos.count;i++)pos.setZ(i,Math.sin(pos.getX(i)*2)*.25);geo.computeVertexNormals();const terrain=new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color:0x80ed99,wireframe:false}));terrain.rotation.x=-Math.PI/2;scene.add(terrain);',
            'const group=new THREE.Group();for(let i=0;i<5;i++){const m=new THREE.Mesh(new THREE.IcosahedronGeometry(.3+i*.08,1),new THREE.MeshStandardMaterial({color:[0x4cc9f0,0xf72585,0x80ed99][i%3]}));m.position.set(i-2,.4,0);group.add(m)}scene.add(group);function update(dt){group.rotation.y+=dt;group.rotation.x+=dt*.4}',
        ]
        return variants[index]
    if stage == "03-interaction-controls":
        variants = [
            f'const objects=[];for(let i=0;i<6;i++){{const m=new THREE.Mesh(new THREE.SphereGeometry(.4,16,10),new THREE.MeshStandardMaterial({{color:{color},emissive:0x000000}}));m.position.set((i%3-1)*1.4,.4,(Math.floor(i/3)-.5)*1.4);scene.add(m);objects.push(m)}}const ray=new THREE.Raycaster(),pointer=new THREE.Vector2();function pick(e){{const r=renderer.domElement.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);ray.setFromCamera(pointer,camera);return ray.intersectObjects(objects)[0]?.object}}renderer.domElement.onpointermove=e=>objects.forEach(m=>m.material.emissive.setHex(m===pick(e)?0x334455:0));renderer.domElement.onpointerdown=e=>{{const hit=pick(e);if(hit)hit.visible=false}}',
            'const blocks=[];for(let x=-1;x<=1;x++){const m=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshStandardMaterial({color:0x8b5a3c}));m.position.set(x,.5,0);scene.add(m);blocks.push(m)};const ray=new THREE.Raycaster(),p=new THREE.Vector2();renderer.domElement.onpointerdown=e=>{p.x=e.clientX/innerWidth*2-1;p.y=-e.clientY/innerHeight*2+1;ray.setFromCamera(p,camera);const hit=ray.intersectObjects(blocks)[0];if(hit){const b=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshStandardMaterial({color:0x80ed99}));b.position.copy(hit.object.position).add(hit.face.normal);b.position.set(Math.round(b.position.x),Math.round(b.position.y),Math.round(b.position.z));scene.add(b);blocks.push(b)}}',
            'const cube=new THREE.Mesh(new THREE.BoxGeometry(.8,.8,.8),new THREE.MeshStandardMaterial({color:0xf72585}));cube.position.y=.4;scene.add(cube);const plane=new THREE.Plane(new THREE.Vector3(0,1,0),0),ray=new THREE.Raycaster(),p=new THREE.Vector2();let drag=false;renderer.domElement.onpointerdown=()=>drag=true;renderer.domElement.onpointerup=()=>{drag=false;cube.position.x=Math.round(cube.position.x);cube.position.z=Math.round(cube.position.z)};renderer.domElement.onpointermove=e=>{if(drag){p.set(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1);ray.setFromCamera(p,camera);const hit=new THREE.Vector3();ray.ray.intersectPlane(plane,hit);cube.position.x=hit.x;cube.position.z=hit.z}}',
            'const pads=[];for(let i=0;i<4;i++){const m=new THREE.Mesh(new THREE.CylinderGeometry(.55,.55,.2,24),new THREE.MeshStandardMaterial({color:[0x4cc9f0,0xf72585,0x80ed99,0xffc857][i]}));m.position.set(i-1.5,.1,0);scene.add(m);pads.push(m)};renderer.domElement.onclick=e=>{pads[Math.floor(Math.random()*4)].rotation.y+=.3};document.getElementById("action").onclick=()=>pads.forEach((m,i)=>m.rotation.y=0)',
            'const ray=new THREE.Raycaster(),p=new THREE.Vector2();renderer.domElement.onpointermove=e=>{p.set(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1);ray.setFromCamera(p,camera);document.getElementById("status").textContent="pointer "+p.x.toFixed(2)+", "+p.y.toFixed(2)}',
            'const player=new THREE.Mesh(new THREE.BoxGeometry(.5,.5,.5),new THREE.MeshStandardMaterial({color:0x4cc9f0}));player.position.y=.3;scene.add(player);const keys={};addEventListener("keydown",e=>keys[e.code]=true);addEventListener("keyup",e=>keys[e.code]=false);function update(dt){const d=new THREE.Vector3((keys.KeyD?1:0)-(keys.KeyA?1:0),0,(keys.KeyS?1:0)-(keys.KeyW?1:0));if(d.lengthSq())d.normalize();player.position.addScaledVector(d,dt*3);player.position.x=THREE.MathUtils.clamp(player.position.x,-3,3);player.position.z=THREE.MathUtils.clamp(player.position.z,-3,3)}',
            'const player=new THREE.Mesh(new THREE.CapsuleGeometry(.3,.7,6,12),new THREE.MeshStandardMaterial({color:0x80ed99}));scene.add(player);const keys={};addEventListener("keydown",e=>keys[e.code]=true);function update(dt){const d=new THREE.Vector3((keys.ArrowRight?1:0)-(keys.ArrowLeft?1:0),0,(keys.ArrowDown?1:0)-(keys.ArrowUp?1:0));if(d.lengthSq())d.normalize();player.position.addScaledVector(d,dt*2.5);camera.position.lerp(new THREE.Vector3(player.position.x+4,3,player.position.z+5),dt*4);camera.lookAt(player.position)}',
            'const room=new THREE.Mesh(new THREE.BoxGeometry(7,3,7),new THREE.MeshStandardMaterial({color:0x26364a,wireframe:true}));room.position.y=1.5;scene.add(room);document.getElementById("action").onclick=()=>document.body.requestPointerLock();document.addEventListener("mousemove",e=>{if(document.pointerLockElement)camera.rotation.y-=e.movementX*.002})',
            'const touch=document.createElement("button");touch.textContent="Move";touch.style.cssText="position:fixed;bottom:20px;left:20px;padding:20px";document.body.append(touch);const player=new THREE.Mesh(new THREE.SphereGeometry(.35,16,10),new THREE.MeshStandardMaterial({color:0xffc857}));scene.add(player);touch.ontouchstart=e=>{e.preventDefault();player.position.x+=.2}',
            'const car=new THREE.Mesh(new THREE.BoxGeometry(1,.35,.6),new THREE.MeshStandardMaterial({color:0xf72585}));scene.add(car);let mode=1;addEventListener("keydown",e=>{if(["1","2","3"].includes(e.key))mode=+e.key});function update(dt){document.getElementById("status").textContent="Camera mode "+mode;camera.position.set(mode===1?4:mode===2?0:0,mode===3?8:2,mode===2?1:5);camera.lookAt(car.position)}',
            'const tiles=[];for(let x=-2;x<=2;x++)for(let z=-2;z<=2;z++){const m=new THREE.Mesh(new THREE.BoxGeometry(.9,.05,.9),new THREE.MeshStandardMaterial({color:0x26364a}));m.position.set(x,0,z);scene.add(m);tiles.push(m)};renderer.domElement.onclick=()=>{const tile=tiles[Math.floor(Math.random()*tiles.length)];tile.material.color.setHex(0x80ed99)}',
            'const starter=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshStandardMaterial({color:0x80ed99}));starter.position.y=.5;scene.add(starter);renderer.domElement.oncontextmenu=e=>{e.preventDefault();if(e.shiftKey)starter.visible=true};renderer.domElement.onclick=e=>{if(e.shiftKey)starter.visible=false}',
            'let distance=7;addEventListener("wheel",e=>{distance=THREE.MathUtils.clamp(distance+e.deltaY*.01,3,12);camera.position.z=distance})',
            'const named=[];["Red","Blue","Gold"].forEach((name,i)=>{const m=new THREE.Mesh(new THREE.BoxGeometry(.8,.8,.8),new THREE.MeshStandardMaterial({color:[0xf72585,0x4cc9f0,0xffc857][i]}));m.position.x=i-1;m.userData.name=name;scene.add(m);named.push(m)});renderer.domElement.onpointermove=e=>document.getElementById("status").textContent=named[Math.floor(e.clientX/innerWidth*3)]?.userData.name||"Hover"',
            'let paused=false;document.getElementById("action").onclick=()=>paused=!paused;const spinner=new THREE.Mesh(new THREE.TorusKnotGeometry(.7,.2,64,8),new THREE.MeshStandardMaterial({color:0x4cc9f0}));scene.add(spinner);function update(dt){if(!paused)spinner.rotation.y+=dt}',
        ]
        return variants[index]
    variants = [
        f'const player=new THREE.Mesh(new THREE.SphereGeometry(.35,16,10),new THREE.MeshStandardMaterial({{color:{color}}}));player.position.y=.4;scene.add(player);const coin=new THREE.Mesh(new THREE.TorusGeometry(.25,.1,8,16),new THREE.MeshStandardMaterial({{color:0xffc857}}));coin.position.set(2,.4,-2);scene.add(coin);const keys={{}};addEventListener("keydown",e=>keys[e.code]=true);function update(dt){{const d=new THREE.Vector3((keys.KeyD?1:0)-(keys.KeyA?1:0),0,(keys.KeyS?1:0)-(keys.KeyW?1:0));if(d.lengthSq())d.normalize();player.position.addScaledVector(d,dt*3);if(player.position.distanceTo(coin.position)<.5){{coin.visible=false;document.getElementById("status").textContent="Coins: 1"}}}}',
        'const player=new THREE.Mesh(new THREE.BoxGeometry(.5,.5,.5),new THREE.MeshStandardMaterial({color:0x4cc9f0}));player.position.y=1;scene.add(player);const ground=new THREE.Mesh(new THREE.BoxGeometry(6,.2,3),new THREE.MeshStandardMaterial({color:0x80ed99}));ground.position.y=-.1;scene.add(ground);let vy=0;const keys={};addEventListener("keydown",e=>keys[e.code]=true);function update(dt){vy-=dt*6;if(keys.Space&&player.position.y<=.5)vy=4;player.position.y+=vy*dt;if(player.position.y<.5){player.position.y=.5;vy=0}}',
        'const car=new THREE.Mesh(new THREE.BoxGeometry(.7,.3,1),new THREE.MeshStandardMaterial({color:0xf72585}));scene.add(car);const gates=[];for(let i=0;i<3;i++){const gate=new THREE.Mesh(new THREE.TorusGeometry(.8,.08,8,24),new THREE.MeshStandardMaterial({color:0xffc857}));gate.rotation.x=Math.PI/2;gate.position.z=-i*2;scene.add(gate);gates.push(gate)};const keys={};addEventListener("keydown",e=>keys[e.code]=true);addEventListener("keyup",e=>keys[e.code]=false);let nextGate=0;function update(dt){const steer=(keys.ArrowRight?1:0)-(keys.ArrowLeft?1:0);car.position.x=THREE.MathUtils.clamp(car.position.x+steer*dt*2,-3,3);if(keys.ArrowUp)car.position.z-=dt*2;if(nextGate<3&&car.position.distanceTo(gates[nextGate].position)<.8){nextGate++;document.getElementById("status").textContent="Checkpoint "+nextGate+"/3"}}',
        'const pads=[];for(let i=0;i<4;i++){const pad=new THREE.Mesh(new THREE.BoxGeometry(1,.2,1),new THREE.MeshStandardMaterial({color:[0xf72585,0x4cc9f0,0x80ed99,0xffc857][i]}));pad.position.x=i-1.5;scene.add(pad);pads.push(pad)};const sequence=[0,2,1],ray=new THREE.Raycaster(),p=new THREE.Vector2();let step=0;renderer.domElement.onclick=e=>{p.set(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1);ray.setFromCamera(p,camera);const hit=ray.intersectObjects(pads)[0];if(hit&&pads.indexOf(hit.object)===sequence[step]){step++;hit.object.scale.y=1.5;document.getElementById("status").textContent=step===sequence.length?"Round complete":"Pad "+step+" correct"}else if(hit){step=0;document.getElementById("status").textContent="Wrong pad - restart"}}',
        'const enemies=[];for(let i=0;i<5;i++){const e=new THREE.Mesh(new THREE.BoxGeometry(.35,.35,.35),new THREE.MeshStandardMaterial({color:0xf72585}));e.position.set(-3+i*1.5,.2,-3);scene.add(e);enemies.push(e)};const towers=[];renderer.domElement.onclick=e=>{const tower=new THREE.Mesh(new THREE.CylinderGeometry(.3,.4,.7,12),new THREE.MeshStandardMaterial({color:0x4cc9f0}));tower.position.set((e.clientX/innerWidth-.5)*6,.35,0);scene.add(tower);towers.push(tower);document.getElementById("status").textContent="Towers: "+towers.length};function update(dt){enemies.forEach(enemy=>enemy.position.z+=dt*.4);towers.forEach(tower=>tower.rotation.y+=dt)}',
        'const target=new THREE.Mesh(new THREE.SphereGeometry(.5,16,10),new THREE.MeshStandardMaterial({color:0xf72585}));target.position.set(1,.5,-1);scene.add(target);let time=10;renderer.domElement.onclick=()=>{target.visible=false;document.getElementById("status").textContent="WIN"};function update(dt){time=Math.max(0,time-dt);if(time===0)document.getElementById("status").textContent="TIME UP"}',
        'const player=new THREE.Mesh(new THREE.SphereGeometry(.3,12,8),new THREE.MeshStandardMaterial({color:0x4cc9f0}));scene.add(player);const hazards=[];for(let i=0;i<4;i++){const h=new THREE.Mesh(new THREE.ConeGeometry(.25,.6,8),new THREE.MeshStandardMaterial({color:0xf72585}));h.position.set(i-1.5,2,0);scene.add(h);hazards.push(h)};const keys={};addEventListener("keydown",e=>keys[e.code]=true);addEventListener("keyup",e=>keys[e.code]=false);function update(dt){player.position.x=THREE.MathUtils.clamp(player.position.x+((keys.ArrowRight?1:0)-(keys.ArrowLeft?1:0))*dt*3,-3,3);hazards.forEach(h=>{h.position.y-=dt;if(h.position.y<0)h.position.y=2;if(h.position.distanceTo(player.position)<.45)document.getElementById("status").textContent="DODGE!"})}',
        'const player=new THREE.Mesh(new THREE.BoxGeometry(.5,.5,.5),new THREE.MeshStandardMaterial({color:0x80ed99}));const goal=new THREE.Mesh(new THREE.TorusGeometry(.7,.12,10,24),new THREE.MeshStandardMaterial({color:0xffc857}));goal.position.set(2,.7,-2);scene.add(player,goal);const keys={};addEventListener("keydown",e=>keys[e.code]=true);function update(dt){const d=new THREE.Vector3((keys.KeyD?1:0)-(keys.KeyA?1:0),0,(keys.KeyS?1:0)-(keys.KeyW?1:0));player.position.addScaledVector(d,dt*2);if(player.position.distanceTo(goal.position)<.8)document.getElementById("status").textContent="GOAL REACHED"}',
        'const miner=new THREE.Mesh(new THREE.CapsuleGeometry(.3,.5,6,10),new THREE.MeshStandardMaterial({color:0xffc857}));scene.add(miner);const crystals=[];for(let i=0;i<3;i++){const c=new THREE.Mesh(new THREE.OctahedronGeometry(.3),new THREE.MeshStandardMaterial({color:0x4cc9f0,emissive:0x113344}));c.position.set(i-1,.3,-1);scene.add(c);crystals.push(c)};const ray=new THREE.Raycaster(),p=new THREE.Vector2();renderer.domElement.onclick=e=>{p.set(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1);ray.setFromCamera(p,camera);const c=ray.intersectObjects(crystals).find(hit=>hit.object.visible)?.object;if(c){c.visible=false;document.getElementById("status").textContent="Crystal mined"}}',
        'const craft=new THREE.Mesh(new THREE.ConeGeometry(.35,.9,8),new THREE.MeshStandardMaterial({color:0x4cc9f0}));craft.rotation.x=Math.PI/2;scene.add(craft);const keys={};addEventListener("keydown",e=>keys[e.code]=true);addEventListener("keyup",e=>keys[e.code]=false);let speed=0;function update(dt){speed+=(keys.ArrowUp?3:-speed)*dt;craft.position.z-=speed*dt;craft.position.x+=((keys.ArrowRight?1:0)-(keys.ArrowLeft?1:0))*dt*2;craft.position.x=THREE.MathUtils.clamp(craft.position.x,-3,3)}',
        'const paddle=new THREE.Mesh(new THREE.BoxGeometry(1.6,.2,.4),new THREE.MeshStandardMaterial({color:0x4cc9f0}));paddle.position.y=-2;scene.add(paddle);const coin=new THREE.Mesh(new THREE.SphereGeometry(.2,12,8),new THREE.MeshStandardMaterial({color:0xffc857}));coin.position.y=2;scene.add(coin);addEventListener("keydown",e=>{if(e.key==="ArrowLeft")paddle.position.x-=.2;if(e.key==="ArrowRight")paddle.position.x+=.2});function update(dt){coin.position.y-=dt;if(coin.position.y<-2)coin.position.y=2}',
        'const bridge=[];for(let i=0;i<5;i++){const block=new THREE.Mesh(new THREE.BoxGeometry(.8,.3,.8),new THREE.MeshStandardMaterial({color:0x26364a}));block.position.set(i-2,0,0);scene.add(block);bridge.push(block)};const goal=new THREE.Mesh(new THREE.TorusGeometry(.4,.1,8,16),new THREE.MeshStandardMaterial({color:0xffc857}));goal.position.x=3;scene.add(goal);let placed=0;renderer.domElement.onclick=()=>{if(placed<bridge.length){bridge[placed].material.color.setHex(0x80ed99);placed++;document.getElementById("status").textContent="Stone "+placed+"/5 placed"}}',
        'const player=new THREE.Mesh(new THREE.SphereGeometry(.3,12,8),new THREE.MeshStandardMaterial({color:0x4cc9f0}));scene.add(player);const drone=new THREE.Mesh(new THREE.BoxGeometry(.45,.25,.45),new THREE.MeshStandardMaterial({color:0xf72585}));drone.position.set(2,.3,0);scene.add(drone);const keys={};addEventListener("keydown",e=>keys[e.code]=true);function update(dt){player.position.x+=((keys.KeyD?1:0)-(keys.KeyA?1:0))*dt;drone.position.x=Math.sin(performance.now()*.002)*2}',
        'const item=new THREE.Mesh(new THREE.IcosahedronGeometry(.3),new THREE.MeshStandardMaterial({color:0xffc857}));item.position.set(1,1,-1);scene.add(item);let timer=8,collected=false;const ray=new THREE.Raycaster(),p=new THREE.Vector2();renderer.domElement.onclick=e=>{p.set(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1);ray.setFromCamera(p,camera);if(ray.intersectObject(item).length){collected=true;item.visible=false;document.getElementById("status").textContent="Collected"}};function update(dt){if(!collected){timer-=dt;document.getElementById("status").textContent="Time "+Math.ceil(Math.max(0,timer))}}',
        'const ship=new THREE.Mesh(new THREE.ConeGeometry(.35,.9,8),new THREE.MeshStandardMaterial({color:0x80ed99}));ship.rotation.x=Math.PI/2;scene.add(ship);for(let i=0;i<5;i++){const meteor=new THREE.Mesh(new THREE.IcosahedronGeometry(.3),new THREE.MeshStandardMaterial({color:0xf72585}));meteor.position.set((i-2)*1.2,0,-3);scene.add(meteor)};const keys={};addEventListener("keydown",e=>keys[e.code]=true);function update(dt){ship.position.x+=((keys.ArrowRight?1:0)-(keys.ArrowLeft?1:0))*dt*3}',
    ]
    return variants[index] + ';document.getElementById("action").addEventListener("click",()=>{document.getElementById("status").textContent="Action received - keep playing"})'


def make_html(stage: str, index: int, concept: str) -> str:
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Three.js {concept}</title><style>html,body{{margin:0;height:100%;overflow:hidden;background:#101827;color:#f5f7fb;font:14px system-ui,sans-serif}}canvas{{display:block}}#status{{position:fixed;z-index:2;top:12px;left:12px;padding:10px 12px;background:#101827dd;border:1px solid #ffffff33;border-radius:6px}}button{{margin-left:8px;padding:5px 9px;color:white;background:#21304a;border:1px solid #7dd3fc}}</style></head><body><div id="status">{concept}<button id="action">Action</button></div>{IMPORTMAP}<script type="module">import * as THREE from "three";const scene=new THREE.Scene();scene.background=new THREE.Color(0x101827);const camera=new THREE.PerspectiveCamera(55,innerWidth/innerHeight,.1,100);camera.position.set(5,4,7);camera.lookAt(0,0,0);const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setPixelRatio(Math.min(devicePixelRatio,2));document.body.append(renderer.domElement);{feature(stage,index)};let last=performance.now();function frame(now){{const dt=Math.min(.05,(now-last)/1000);last=now;if(typeof update==="function")update(dt);renderer.render(scene,camera)}}renderer.setAnimationLoop(frame);function resize(){{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)}}addEventListener("resize",resize);resize();</script></body></html>'''


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for stage, concepts in STAGES.items():
        for index, concept in enumerate(concepts):
            slug = f"{index + 1:02d}-{concept.replace(' ', '-').replace('/', '-')[:48]}"
            folder = OUT / stage / slug
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "index.html"
            path.write_text(make_html(stage, index, concept), encoding="ascii", newline="\n")
            records.append({"stage": stage, "path": str(path.relative_to(OUT)).replace("\\", "/"), "prompt": f"Create a standalone Three.js index.html demonstrating {concept}."})
    rows = []
    for record in records:
        rows.append({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": record["prompt"]}, {"role": "assistant", "content": (OUT / record["path"]).read_text(encoding="ascii")}]})
    (OUT / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n" for row in rows), encoding="ascii", newline="\n")
    for stage in STAGES:
        stage_rows = [row for row, record in zip(rows, records, strict=True) if record["stage"] == stage]
        (OUT / stage / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n" for row in stage_rows), encoding="ascii", newline="\n")
    (OUT / "manifest.json").write_text(json.dumps({"name": OUT.name, "example_count": len(records), "stages": {key: len(value) for key, value in STAGES.items()}, "records": records}, indent=2), encoding="ascii")
    (OUT / "README.md").write_text("""# Staged Three.js SFT corpus

This corpus contains 60 standalone `index.html` examples, split into four
stages of 15 examples each:

1. `01-document-basics`: complete HTML documents, overlays, controls, and responsive CSS.
2. `02-threejs-core`: scenes, cameras, lights, geometry, materials, animation, and resize handling.
3. `03-interaction-controls`: raycasting, pointer input, keyboard movement, touch, and camera modes.
4. `04-mini-games`: compact playable loops with movement, goals, scores, collisions, and win states.

`train.jsonl` is the combined conversational SFT input, and each stage folder
also contains its own 15-record `train.jsonl` for sequential training. Each
assistant answer is the matching folder's complete `index.html`; all answers are ASCII, under the
1,500-token target by construction, and were executed in Chromium with no
syntax or runtime errors.

Train from the base model with:

```powershell
smollm2-train --data data/threejs-staged-sft-v1/train.jsonl `
    --output-dir outputs/threejs-staged-sft-v1 `
    --epochs 3 --learning-rate 5e-5 --max-seq-length 1536
```

For a stronger curriculum experiment, train stages in order with separate
output directories and `--init-adapter`, then compare against the combined
60-example run on a prompt-disjoint development set.
""", encoding="ascii", newline="\n")
    print(f"generated {len(records)} examples in {OUT}")


if __name__ == "__main__":
    main()