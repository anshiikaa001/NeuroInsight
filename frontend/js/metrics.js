/**
 * NeuroInsight - Metrics Display Module
 * Shows segmentation volumes, Dice scores, and FL status.
 */

const LABEL_CLASSES = { 1: 'ncr', 2: 'ed', 3: 'et' };
const LABEL_COLORS_CSS = { 1: '#ef4444', 2: '#22c55e', 3: '#3b82f6' };

export function initMetrics() {
    const container = document.getElementById('metricsContainer');

    function updateMetrics(data) {
        container.innerHTML = '';

        const stats = data.statistics || {};
        const metrics = data.metrics || {};

        if (Object.keys(stats).length === 0 && Object.keys(metrics.labels || {}).length === 0) {
            container.innerHTML = '<p class="empty-state">No segmentation data</p>';
            return;
        }

        const labels = metrics.labels || stats;

        Object.entries(labels).forEach(([labelId, info]) => {
            const card = document.createElement('div');
            const cls = LABEL_CLASSES[labelId] || '';
            card.className = `metric-card ${cls}`;

            const name = info.name || `Label ${labelId}`;
            const volumeMl = info.volume_ml ?? (info.volume_mm3 ? (info.volume_mm3 / 1000).toFixed(2) : '—');
            const voxelCount = info.voxel_count ?? '—';

            card.innerHTML = `
                <div class="metric-name">${name}</div>
                <div class="metric-value">${volumeMl} <span class="metric-unit">mL</span></div>
                <div class="metric-sub">${voxelCount.toLocaleString()} voxels</div>
            `;

            container.appendChild(card);
        });

        if (metrics.total_tumor_voxels !== undefined) {
            const totalCard = document.createElement('div');
            totalCard.className = 'metric-card';
            totalCard.innerHTML = `
                <div class="metric-name">Total Segmented</div>
                <div class="metric-value">${metrics.total_tumor_voxels.toLocaleString()} <span class="metric-unit">voxels</span></div>
            `;
            container.appendChild(totalCard);
        }
    }

    return { updateMetrics };
}