/**
 * NeuroInSight - Three.js 3D Viewer
 * Interactive 3D visualization with clipping plane cross-section.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';

const API_BASE = '';

const LABEL_COLORS = {
    0: 0x9ca3af,
    1: 0xef4444,
    2: 0x22c55e,
    3: 0x3b82f6,
};

const LABEL_NAMES = {
    0: 'Brain',
    1: 'NCR',
    2: 'ED',
    3: 'ET',
};

export function initViewer3D() {
    const container      = document.getElementById('threeContainer');
    const emptyState     = document.getElementById('threeEmpty');
    const wireframeToggle    = document.getElementById('wireframeToggle');
    const autoRotateToggle   = document.getElementById('autoRotateToggle');
    const labelTogglesContainer = document.getElementById('labelToggles');
    const clipSlider     = document.getElementById('clipSlider');
    const clipLabel      = document.getElementById('clipLabel');

    // Camera preset buttons
    const btnTop   = document.getElementById('camTop');
    const btnFront = document.getElementById('camFront');
    const btnSide  = document.getElementById('camSide');
    const btnReset = document.getElementById('camReset');

    let scene, camera, renderer, controls;
    let meshGroups  = {};   // labelId -> THREE.Group (visible meshes)
    let stencilObjs = [];   // stencil writers + cap planes, rebuilt each load
    let animationId = null;
    let hitTargets = [];    // [{mesh, labelId}]
    let hoveredLabel = null;
    let pointerDownPos = null;
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    // Clip plane: normal points -Y, so it shows everything where y <= constant
    const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e9);

    // ── Scene setup ──────────────────────────────────────────────────────────

    function initScene() {
        scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0a0e17);

        camera = new THREE.PerspectiveCamera(50, container.clientWidth / container.clientHeight, 0.1, 2000);
        camera.position.set(0, 0, 300);

        renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true });
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.setPixelRatio(window.devicePixelRatio);
        renderer.localClippingEnabled = true;
        container.appendChild(renderer.domElement);

        controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.08;
        controls.minDistance   = 50;
        controls.maxDistance   = 1000;

        scene.add(new THREE.AmbientLight(0xffffff, 0.5));
        const d1 = new THREE.DirectionalLight(0xffffff, 0.8);
        d1.position.set(100, 200, 150);
        scene.add(d1);
        const d2 = new THREE.DirectionalLight(0x88aaff, 0.4);
        d2.position.set(-100, -100, -100);
        scene.add(d2);

        window.addEventListener('resize', onResize);
        document.querySelector('.panel-center')?.addEventListener('scroll', onResize);
        new ResizeObserver(onResize).observe(container);

        const hoverTooltip3D = document.getElementById('hoverTooltip');
        const LABEL_CSS_COLOR_3D = { 0: '#9ca3af', 1: '#ef4444', 2: '#22c55e', 3: '#3b82f6' };

        renderer.domElement.addEventListener('mousemove', (e) => {
            if (!hitTargets.length) return;
            const rect = renderer.domElement.getBoundingClientRect();
            mouse.x =  ((e.clientX - rect.left) / rect.width)  * 2 - 1;
            mouse.y = -((e.clientY - rect.top)  / rect.height) * 2 + 1;
            raycaster.setFromCamera(mouse, camera);
            const hits = raycaster.intersectObjects(hitTargets.map(h => h.mesh));
            const hit  = hits.length ? hitTargets.find(h => h.mesh === hits[0].object) : null;
            setHover3D(hit?.labelId ?? null);
            if (hit) {
                hoverTooltip3D.textContent = LABEL_NAMES[hit.labelId] ?? `Label ${hit.labelId}`;
                hoverTooltip3D.style.background = LABEL_CSS_COLOR_3D[hit.labelId] ?? '#00d4ff';
                hoverTooltip3D.style.left = (e.clientX + 14) + 'px';
                hoverTooltip3D.style.top  = (e.clientY - 10) + 'px';
                hoverTooltip3D.style.display = 'block';
            } else {
                hoverTooltip3D.style.display = 'none';
            }
        });

        renderer.domElement.addEventListener('mouseleave', () => {
            setHover3D(null);
            hoverTooltip3D.style.display = 'none';
        });

        renderer.domElement.addEventListener('pointerdown', e => {
            pointerDownPos = { x: e.clientX, y: e.clientY };
        });

        renderer.domElement.addEventListener('pointerup', e => {
            if (!pointerDownPos) return;
            const dx = e.clientX - pointerDownPos.x;
            const dy = e.clientY - pointerDownPos.y;
            pointerDownPos = null;
            if (Math.sqrt(dx * dx + dy * dy) > 5) return;
            if (hoveredLabel !== null) {
                document.dispatchEvent(new CustomEvent('neuroInsight:regionclick',
                    { detail: { labelId: hoveredLabel } }));
            }
        });

        animate();
    }

    function onResize() {
        if (!camera || !renderer) return;
        camera.aspect = container.clientWidth / container.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(container.clientWidth, container.clientHeight);
    }

    function animate() {
        animationId = requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
    }

    // ── Stencil cap helpers ───────────────────────────────────────────────────
    //
    // For each region mesh we add three extra objects that together produce
    // a filled solid cap at the clip plane:
    //
    //   1. Back-face stencil writer  – same geometry, BackSide, increments stencil
    //   2. Front-face stencil writer – same geometry, FrontSide, decrements stencil
    //      → after both passes, stencil > 0 only INSIDE the mesh volume
    //   3. Cap PlaneGeometry         – horizontal plane, renders only where stencil > 0
    //      → gives a filled, colored cross-section at the clip boundary
    //
    // All three use clippingPlanes so they don't draw outside the clipped region.

    function buildStencilCap(geometry, color, renderOrder) {
        const objs = [];

        // 1. Back-face stencil increment
        const backMat = new THREE.MeshBasicMaterial({
            colorWrite: false,
            depthWrite: false,
            side: THREE.BackSide,
            clippingPlanes: [clipPlane],
            stencilWrite:   true,
            stencilFunc:    THREE.AlwaysStencilFunc,
            stencilFail:    THREE.KeepStencilOp,
            stencilZFail:   THREE.KeepStencilOp,
            stencilZPass:   THREE.IncrementWrapStencilOp,
        });
        const backMesh = new THREE.Mesh(geometry, backMat);
        backMesh.renderOrder = renderOrder;
        objs.push(backMesh);

        // 2. Front-face stencil decrement
        const frontMat = new THREE.MeshBasicMaterial({
            colorWrite: false,
            depthWrite: false,
            side: THREE.FrontSide,
            clippingPlanes: [clipPlane],
            stencilWrite:   true,
            stencilFunc:    THREE.AlwaysStencilFunc,
            stencilFail:    THREE.KeepStencilOp,
            stencilZFail:   THREE.KeepStencilOp,
            stencilZPass:   THREE.DecrementWrapStencilOp,
        });
        const frontMesh = new THREE.Mesh(geometry, frontMat);
        frontMesh.renderOrder = renderOrder;
        objs.push(frontMesh);

        // 3. Cap plane (large flat disc at the clip boundary)
        const capGeo = new THREE.PlaneGeometry(2000, 2000);
        const capMat = new THREE.MeshBasicMaterial({
            color,
            side: THREE.DoubleSide,
            stencilWrite: true,
            stencilRef:   0,
            stencilFunc:  THREE.NotEqualStencilFunc,
            stencilFail:  THREE.ZeroStencilOp,
            stencilZFail: THREE.ZeroStencilOp,
            stencilZPass: THREE.ZeroStencilOp,
        });
        const cap = new THREE.Mesh(capGeo, capMat);
        cap.rotation.x = -Math.PI / 2; // lay flat in XZ plane
        cap.renderOrder = renderOrder + 0.1;
        objs.push(cap);

        return objs;
    }

    function updateCapPositions() {
        // The clip plane shows y <= constant, so the cap sits at y = constant
        // clipPlane: normal=(0,-1,0), constant=C  →  keeps y <= C
        const y = clipPlane.constant;
        stencilObjs.forEach(obj => {
            if (obj.geometry?.type === 'PlaneGeometry') {
                obj.position.y = y;
            }
        });
    }

    // ── Mesh loading ──────────────────────────────────────────────────────────

    function clearScene() {
        Object.values(meshGroups).forEach(group => {
            scene.remove(group);
            group.traverse(c => { c.geometry?.dispose(); c.material?.dispose(); });
        });
        stencilObjs.forEach(o => {
            scene.remove(o);
            o.geometry?.dispose();
            o.material?.dispose();
        });
        meshGroups  = {};
        stencilObjs = [];
    }

    async function loadScan(scanId) {
        clearScene();
        if (!scene) initScene();
        emptyState.style.display = 'none';

        const loader = new OBJLoader();
        let order = 1;

        for (const [labelId, color] of Object.entries(LABEL_COLORS)) {
            const url = `${API_BASE}/api/model3d/${scanId}?label=${labelId}`;
            try {
                const resp = await fetch(url);
                if (!resp.ok) continue;
                const text = await resp.text();
                if (!text.includes('v ')) continue;

                const obj = loader.parse(text);
                const isBrain = labelId === '0';

                obj.traverse(child => {
                    if (!child.isMesh) return;

                    child.material = new THREE.MeshPhongMaterial({
                        color,
                        transparent: true,
                        opacity:     isBrain ? 0.12 : 0.75,
                        side:        THREE.DoubleSide,
                        shininess:   isBrain ? 5 : 30,
                        wireframe:   wireframeToggle.checked,
                        clippingPlanes: [clipPlane],
                        depthWrite:  !isBrain,
                    });
                    child.renderOrder = isBrain ? 0 : order + 0.5;

                    if (!isBrain) {
                        const capObjs = buildStencilCap(child.geometry, color, order);
                        capObjs.forEach(o => {
                            o.position.copy(child.position);
                            o.rotation.copy(child.rotation);
                            o.scale.copy(child.scale);
                            scene.add(o);
                            stencilObjs.push(o);
                        });
                    }
                });

                meshGroups[labelId] = obj;
                scene.add(obj);
                if (!isBrain) order += 2;
            } catch { /* label not available */ }
        }

        // Fallback: combined mesh
        if (Object.keys(meshGroups).length === 0) {
            try {
                const resp = await fetch(`${API_BASE}/api/model3d/${scanId}`);
                if (resp.ok) {
                    const text = await resp.text();
                    if (text.includes('v ')) {
                        const obj = loader.parse(text);
                        obj.traverse(child => {
                            if (child.isMesh) {
                                child.material = new THREE.MeshPhongMaterial({
                                    color: 0x00d4ff,
                                    transparent: true,
                                    opacity: 0.7,
                                    side: THREE.DoubleSide,
                                    wireframe: wireframeToggle.checked,
                                    clippingPlanes: [clipPlane],
                                });
                                child.renderOrder = 1.5;
                                buildStencilCap(child.geometry, 0x00d4ff, 1)
                                    .forEach(o => { scene.add(o); stencilObjs.push(o); });
                            }
                        });
                        meshGroups['combined'] = obj;
                        scene.add(obj);
                    }
                }
            } catch { /* no mesh */ }
        }

        centerCamera();

        hitTargets = [];
        Object.entries(meshGroups).forEach(([labelId, group]) => {
            if (labelId === '0') return; // brain tissue — not clickable
            group.traverse(child => {
                if (child.isMesh) hitTargets.push({ mesh: child, labelId: parseInt(labelId) });
            });
        });

        buildLabelToggles();
        resetClipSlider();
        const clipContainer = document.getElementById('clipSliderContainer');
        if (clipContainer) clipContainer.style.display = 'flex';
    }

    // ── Camera & UI ───────────────────────────────────────────────────────────

    function centerCamera() {
        const box = new THREE.Box3();
        Object.values(meshGroups).forEach(g => box.expandByObject(g));
        if (box.isEmpty()) return;

        const center = box.getCenter(new THREE.Vector3());
        const size   = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);

        Object.values(meshGroups).forEach(g => g.position.sub(center));
        stencilObjs.forEach(o => {
            if (o.geometry?.type !== 'PlaneGeometry') o.position.sub(center);
        });

        camera.position.set(0, 0, maxDim * 1.5);
        controls.target.set(0, 0, 0);
        controls.update();

        // Set slider range to model Y extent (after centering, centered on 0)
        const halfH = size.y / 2;
        if (clipSlider) {
            clipSlider.min  = -halfH;
            clipSlider.max  =  halfH;
            clipSlider.step = halfH / 100;
        }
    }

    function resetClipSlider() {
        if (!clipSlider) return;
        clipSlider.value = clipSlider.max; // full model visible by default
        clipPlane.constant = parseFloat(clipSlider.max) + 1;
        if (clipLabel) clipLabel.textContent = 'Full';
        updateCapPositions();
    }

    function buildLabelToggles() {
        labelTogglesContainer.innerHTML = '';
        Object.entries(meshGroups).forEach(([labelId, group]) => {
            const btn = document.createElement('button');
            btn.className = 'label-toggle-btn active';
            const name     = LABEL_NAMES[labelId] || 'Model';
            const colorHex = LABEL_COLORS[labelId];
            const colorStr = colorHex ? `#${colorHex.toString(16).padStart(6, '0')}` : '#00d4ff';
            btn.innerHTML  = `<span class="label-dot" style="background:${colorStr}"></span>${name}`;
            btn.addEventListener('click', () => {
                btn.classList.toggle('active');
                group.visible = btn.classList.contains('active');
            });
            labelTogglesContainer.appendChild(btn);
        });
    }

    // ── Region hover + click ──────────────────────────────────────────────────

    const LABEL_HEX = { 0: 0x9ca3af, 1: 0xef4444, 2: 0x22c55e, 3: 0x3b82f6 };

    function setHover3D(labelId) {
        if (labelId === hoveredLabel) return;
        if (hoveredLabel !== null) {
            hitTargets.filter(h => h.labelId === hoveredLabel).forEach(h => {
                h.mesh.material.emissive.setHex(0x000000);
                h.mesh.material.emissiveIntensity = 0;
            });
        }
        hoveredLabel = labelId;
        if (labelId !== null) {
            hitTargets.filter(h => h.labelId === labelId).forEach(h => {
                h.mesh.material.emissive.setHex(LABEL_HEX[labelId] ?? 0xffffff);
                h.mesh.material.emissiveIntensity = 0.4;
            });
            container.style.cursor = 'pointer';
        } else {
            container.style.cursor = 'default';
        }
    }

    // ── Event listeners ───────────────────────────────────────────────────────

    wireframeToggle.addEventListener('change', () => {
        Object.values(meshGroups).forEach(group => {
            group.traverse(child => {
                if (child.isMesh && child.material) child.material.wireframe = wireframeToggle.checked;
            });
        });
    });

    // Auto-rotate
    if (autoRotateToggle) {
        autoRotateToggle.addEventListener('change', () => {
            if (controls) controls.autoRotate = autoRotateToggle.checked;
        });
    }

    // Smooth camera transition to a target position
    function flyTo(position, up = new THREE.Vector3(0, 1, 0)) {
        if (!camera || !controls) return;
        const dist = camera.position.distanceTo(controls.target) || 300;
        camera.position.copy(position.clone().normalize().multiplyScalar(dist));
        camera.up.copy(up);
        controls.update();
    }

    if (btnTop)   btnTop.addEventListener('click',   () => flyTo(new THREE.Vector3(0, 1, 0),  new THREE.Vector3(0, 0, -1)));
    if (btnFront) btnFront.addEventListener('click', () => flyTo(new THREE.Vector3(0, 0, 1),  new THREE.Vector3(0, 1, 0)));
    if (btnSide)  btnSide.addEventListener('click',  () => flyTo(new THREE.Vector3(1, 0, 0),  new THREE.Vector3(0, 1, 0)));
    if (btnReset) btnReset.addEventListener('click',  () => {
        if (!camera || !controls) return;
        const box = new THREE.Box3();
        Object.values(meshGroups).forEach(g => box.expandByObject(g));
        const size = box.getSize(new THREE.Vector3());
        const dist = Math.max(size.x, size.y, size.z) * 1.5;
        camera.position.set(0, 0, dist);
        camera.up.set(0, 1, 0);
        controls.target.set(0, 0, 0);
        controls.update();
    });

    function emitFraction() {
        if (!clipSlider) return;
        const min = parseFloat(clipSlider.min);
        const max = parseFloat(clipSlider.max);
        const val = parseFloat(clipSlider.value);
        const fraction = max > min ? (val - min) / (max - min) : 0;
        document.dispatchEvent(new CustomEvent('neuroInsight:clipmove', { detail: { fraction } }));
    }

    function setFraction(fraction) {
        if (!clipSlider) return;
        const min = parseFloat(clipSlider.min);
        const max = parseFloat(clipSlider.max);
        const val = min + fraction * (max - min);
        clipSlider.value = val;
        clipPlane.constant = val;
        updateCapPositions();
        if (clipLabel) {
            clipLabel.textContent = val >= max ? 'Full' : `${Math.round(fraction * 100)}%`;
        }
    }

    if (clipSlider) {
        clipSlider.addEventListener('input', () => {
            const val = parseFloat(clipSlider.value);
            const max = parseFloat(clipSlider.max);
            clipPlane.constant = val;
            updateCapPositions();
            if (clipLabel) {
                clipLabel.textContent = val >= max ? 'Full' : `${Math.round(((val - parseFloat(clipSlider.min)) / (max - parseFloat(clipSlider.min))) * 100)}%`;
            }
            emitFraction();
        });
    }

    return { loadScan, setFraction };
}