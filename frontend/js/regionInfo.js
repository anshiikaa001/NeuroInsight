/**
 * NeuroInsight - Region Info Panel
 * Shows per-region metrics and AI explanation when a tumor region is clicked.
 */

const LABEL_NAMES_JS = { 1: 'Necrotic Core (NCR)', 2: 'Edema (ED)', 3: 'Enhancing Tumor (ET)' };
const LABEL_COLORS_JS = { 1: '#ef4444', 2: '#22c55e', 3: '#3b82f6' };

export function initRegionInfo() {
    const panel     = document.getElementById('regionInfoPanel');
    const header    = document.getElementById('regionInfoHeader');
    const dotEl     = document.getElementById('regionDot');
    const nameEl    = document.getElementById('regionName');
    const metricsEl = document.getElementById('regionMetrics');
    const explEl    = document.getElementById('regionExplanation');

    panel.querySelector('.region-info-close').addEventListener('click', hide);

    function show(scanId, labelId, metricsData) {
        const color = LABEL_COLORS_JS[labelId] ?? '#00d4ff';
        const name  = LABEL_NAMES_JS[labelId]  ?? `Label ${labelId}`;

        header.style.borderLeftColor = color;
        dotEl.style.background       = color;
        nameEl.textContent           = name;

        const stats = (metricsData?.statistics ?? {})[String(labelId)] ?? {};
        const vol   = stats.volume_ml   != null ? stats.volume_ml.toFixed(2)         : '—';
        const vox   = stats.voxel_count != null ? stats.voxel_count.toLocaleString() : '—';

        metricsEl.innerHTML = `
            <div class="ri-metric"><span class="ri-val">${vol}</span><span class="ri-unit">mL</span></div>
            <div class="ri-metric"><span class="ri-val">${vox}</span><span class="ri-unit">voxels</span></div>
        `;

        explEl.innerHTML = '<div class="region-spinner"></div>';
        panel.classList.add('visible');

        fetch(`/api/explain/${scanId}/${labelId}`)
            .then(r => r.json())
            .then(d => { explEl.textContent = d.explanation ?? '—'; })
            .catch(() => { explEl.textContent = 'Explanation unavailable.'; });
    }

    function hide() { panel.classList.remove('visible'); }

    return { show, hide };
}