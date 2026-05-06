/**
 * NeuroInsight - 2D Slice Viewer
 * Canvas-based viewer with axis selection, slice navigation, and segmentation overlay.
 */

const API_BASE = '';

export function initSliceViewer() {
    const canvas = document.getElementById('sliceCanvas');
    const ctx = canvas.getContext('2d');
    const slider = document.getElementById('sliceSlider');
    const sliderContainer = document.getElementById('sliceSliderContainer');
    const sliceIndexLabel = document.getElementById('sliceIndex');
    const overlayToggle = document.getElementById('overlayToggle');
    const emptyState = document.getElementById('sliceEmpty');
    const axisButtons = document.querySelectorAll('.axis-btn');

    let currentScanId = null;
    let currentAxis = 'z';
    let currentSlice = 0;
    let maxSlices = { axial: 0, sagittal: 0, coronal: 0 };
    let imageCache = {};

    const axisToName = { z: 'axial', y: 'coronal', x: 'sagittal' };

    axisButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            axisButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentAxis = btn.dataset.axis;
            currentSlice = 0;
            updateSlider();
            loadSliceImage();
        });
    });

    slider.addEventListener('input', () => {
        currentSlice = parseInt(slider.value);
        sliceIndexLabel.textContent = `${currentSlice} / ${slider.max}`;
        loadSliceImage();
        emitFraction();
    });

    overlayToggle.addEventListener('change', () => {
        loadSliceImage();
    });

    function loadScan(scanId, sliceInfo) {
        currentScanId = scanId;
        imageCache = {};

        maxSlices = {
            axial: sliceInfo.axial || 0,
            sagittal: sliceInfo.sagittal || 0,
            coronal: sliceInfo.coronal || 0,
        };

        currentSlice = Math.floor(getMaxForAxis() / 2);
        emptyState.style.display = 'none';
        sliderContainer.style.display = 'flex';
        updateSlider();
        loadSliceImage();

        prefetchSlices();
    }

    function getMaxForAxis() {
        return maxSlices[axisToName[currentAxis]] || 0;
    }

    function updateSlider() {
        const max = Math.max(0, getMaxForAxis() - 1);
        slider.max = max;
        slider.value = Math.min(currentSlice, max);
        currentSlice = parseInt(slider.value);
        sliceIndexLabel.textContent = `${currentSlice} / ${max}`;
    }

    async function loadSliceImage() {
        if (!currentScanId) return;

        const overlay = overlayToggle.checked;
        const cacheKey = `${currentScanId}_${currentAxis}_${currentSlice}_${overlay}`;

        if (imageCache[cacheKey]) {
            drawImage(imageCache[cacheKey]);
            return;
        }

        const url = `${API_BASE}/api/slice/${currentScanId}/${currentAxis}/${currentSlice}?overlay=${overlay}`;

        try {
            const img = new window.Image();
            img.crossOrigin = 'anonymous';

            await new Promise((resolve, reject) => {
                img.onload = resolve;
                img.onerror = reject;
                img.src = url;
            });

            imageCache[cacheKey] = img;
            drawImage(img);
        } catch {
            ctx.fillStyle = '#111827';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.fillStyle = '#5a6477';
            ctx.font = '14px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('Slice not available', canvas.width / 2, canvas.height / 2);
        }
    }

    function drawImage(img) {
        const size = Math.min(canvas.parentElement.clientWidth, canvas.parentElement.clientHeight, 600);
        canvas.width = size;
        canvas.height = size;

        ctx.fillStyle = '#0a0e17';
        ctx.fillRect(0, 0, size, size);

        const scale = Math.min(size / img.width, size / img.height);
        const w = img.width * scale;
        const h = img.height * scale;
        const x = (size - w) / 2;
        const y = (size - h) / 2;

        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, x, y, w, h);
    }

    function prefetchSlices() {
        const max = getMaxForAxis();
        const mid = Math.floor(max / 2);
        const indices = [mid - 2, mid - 1, mid, mid + 1, mid + 2].filter(i => i >= 0 && i < max);

        indices.forEach(i => {
            [true, false].forEach(overlay => {
                const cacheKey = `${currentScanId}_${currentAxis}_${i}_${overlay}`;
                if (!imageCache[cacheKey]) {
                    const img = new window.Image();
                    img.crossOrigin = 'anonymous';
                    img.src = `${API_BASE}/api/slice/${currentScanId}/${currentAxis}/${i}?overlay=${overlay}`;
                    img.onload = () => { imageCache[cacheKey] = img; };
                }
            });
        });
    }

    canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? 1 : -1;
        const max = Math.max(0, getMaxForAxis() - 1);
        currentSlice = Math.max(0, Math.min(max, currentSlice + delta));
        slider.value = currentSlice;
        sliceIndexLabel.textContent = `${currentSlice} / ${max}`;
        loadSliceImage();
        emitFraction();
    });

    // ── Region hover + click ───────────────────────────────────────────────

    function classifyPixel(r, g, b) {
        const T = 25;
        if ((r - g) > T && (r - b) > T) return 1; // NCR — red dominant
        if ((g - r) > T && (g - b) > T) return 2; // ED  — green dominant
        if ((b - r) > T && (b - g) > T) return 3; // ET  — blue dominant
        return null;
    }

    const hoverTooltip = document.getElementById('hoverTooltip');
    const LABEL_SHORT = { 1: 'NCR', 2: 'ED', 3: 'ET' };
    const LABEL_CSS_COLOR = { 1: '#ef4444', 2: '#22c55e', 3: '#3b82f6' };

    canvas.addEventListener('mousemove', (e) => {
        if (!currentScanId || !overlayToggle.checked) {
            canvas.style.cursor = 'default';
            hoverTooltip.style.display = 'none';
            return;
        }
        const rect = canvas.getBoundingClientRect();
        const cx = Math.floor((e.clientX - rect.left) * (canvas.width  / rect.width));
        const cy = Math.floor((e.clientY - rect.top)  * (canvas.height / rect.height));
        if (cx < 0 || cy < 0 || cx >= canvas.width || cy >= canvas.height) return;
        const [r, g, b] = ctx.getImageData(cx, cy, 1, 1).data;
        const label = classifyPixel(r, g, b);
        canvas.style.cursor = label ? 'pointer' : 'default';
        if (label) {
            hoverTooltip.textContent = LABEL_SHORT[label];
            hoverTooltip.style.background = LABEL_CSS_COLOR[label];
            hoverTooltip.style.left = (e.clientX + 14) + 'px';
            hoverTooltip.style.top  = (e.clientY - 10) + 'px';
            hoverTooltip.style.display = 'block';
        } else {
            hoverTooltip.style.display = 'none';
        }
    });

    canvas.addEventListener('mouseleave', () => {
        hoverTooltip.style.display = 'none';
    });

    canvas.addEventListener('click', (e) => {
        if (!currentScanId || !overlayToggle.checked) return;
        const rect = canvas.getBoundingClientRect();
        const cx = Math.floor((e.clientX - rect.left) * (canvas.width  / rect.width));
        const cy = Math.floor((e.clientY - rect.top)  * (canvas.height / rect.height));
        const [r, g, b] = ctx.getImageData(cx, cy, 1, 1).data;
        const label = classifyPixel(r, g, b);
        if (label) {
            document.dispatchEvent(new CustomEvent('neuroInsight:regionclick',
                { detail: { labelId: label } }));
        }
    });

    function emitFraction() {
        const max = getMaxForAxis() - 1;
        const fraction = max > 0 ? currentSlice / max : 0;
        document.dispatchEvent(new CustomEvent('neuroInsight:slicemove', { detail: { fraction } }));
    }

    // Called by app.js sync logic — moves slice to fraction without re-emitting
    function setFraction(fraction) {
        const max = Math.max(0, getMaxForAxis() - 1);
        currentSlice = Math.round(fraction * max);
        slider.value = currentSlice;
        sliceIndexLabel.textContent = `${currentSlice} / ${max}`;
        loadSliceImage();
    }

    return { loadScan, setFraction };
}