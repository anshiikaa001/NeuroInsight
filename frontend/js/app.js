/**
 * NeuroInsight - Main Application Controller
 * Wires together upload, slice viewer, 3D viewer, and metrics modules.
 */
import { initUpload } from './upload.js';
import { initSliceViewer } from './sliceViewer.js';
import { initViewer3D } from './viewer3d.js';
import { initMetrics } from './metrics.js';
import { initRegionInfo } from './regionInfo.js';

const API_BASE = '';

const state = {
    currentScanId: null,
    scanData: null,
    sliceInfo: null,
    metricsData: null,
};


async function loadScan(scanId) {
    state.currentScanId = scanId;

    try {
        const [metricsRes, sliceInfoRes] = await Promise.all([
            fetch(`${API_BASE}/api/metrics/${scanId}`),
            fetch(`${API_BASE}/api/slice/${scanId}/info`),
        ]);

        const metricsData = await metricsRes.json();
        const sliceInfo = await sliceInfoRes.json();
        state.sliceInfo = sliceInfo;
        state.metricsData = metricsData;

        window.neuroInsightSliceViewer?.loadScan(scanId, sliceInfo);
        window.neuroInsightViewer3D?.loadScan(scanId);
        window.neuroInsightMetrics?.updateMetrics(metricsData);

    } catch (err) {
        console.error('Failed to load scan:', err);
    }
}


function onUploadComplete(data) {
    state.scanData = data;
    state.currentScanId = data.scan_id;
    
    localStorage.setItem(
        "currentScanId",
        data.scan_id
    );

    addScanToHistory(data);
    loadScan(data.scan_id);

}

function addScanToHistory(data) {
    const scanList = document.getElementById('scanList');
    const emptyState = scanList.querySelector('.empty-state');
    if (emptyState) emptyState.remove();

    const existing = scanList.querySelector(`[data-scan-id="${data.scan_id}"]`);
    if (existing) return;

    const item = document.createElement('div');
    item.className = 'scan-item active';
    item.dataset.scanId = data.scan_id;
    item.innerHTML = `
        <div class="scan-item-icon">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
                <rect x="2" y="2" width="12" height="12" rx="2" stroke="#00d4ff" stroke-width="1.5" fill="none"/>
                <line x1="5" y1="6" x2="11" y2="6" stroke="#00d4ff" stroke-width="1"/>
                <line x1="5" y1="8" x2="11" y2="8" stroke="#00d4ff" stroke-width="1"/>
                <line x1="5" y1="10" x2="9" y2="10" stroke="#00d4ff" stroke-width="1"/>
            </svg>
        </div>
        <div class="scan-item-info">
            <div class="scan-item-name">${data.filename || 'Scan'}</div>
            <div class="scan-item-date">${data.timestamp || new Date().toLocaleString()}</div>
        </div>
    `;

    scanList.querySelectorAll('.scan-item').forEach(el => el.classList.remove('active'));
    item.addEventListener('click', () => {
        scanList.querySelectorAll('.scan-item').forEach(el => el.classList.remove('active'));
        item.classList.add('active');
        state.scanData = data;
        loadScan(data.scan_id);
    });

    scanList.prepend(item);
}

async function loadExistingScans() {
    try {
        const res = await fetch(`${API_BASE}/api/scans`);
        const data = await res.json();
        if (data.scans && data.scans.length > 0) {
            data.scans.forEach(scan => addScanToHistory(scan));
        }
    } catch { /* ignore */ }
}

function initSync() {
    const syncToggle = document.getElementById('syncToggle');
    let syncing = false;

    syncToggle.addEventListener('change', () => {
        syncing = syncToggle.checked;
    });

    // 2D slice moved → push fraction to 3D clip
    document.addEventListener('neuroInsight:slicemove', (e) => {
        if (syncing) window.neuroInsightViewer3D?.setFraction(e.detail.fraction);
    });

    // 3D clip moved → push fraction to 2D slice
    document.addEventListener('neuroInsight:clipmove', (e) => {
        if (syncing) window.neuroInsightSliceViewer?.setFraction(e.detail.fraction);
    });
}

async function init() {
    initUpload(onUploadComplete);
    window.neuroInsightSliceViewer = initSliceViewer();
    window.neuroInsightViewer3D = initViewer3D();
    window.neuroInsightMetrics = initMetrics();
    window.neuroInsightRegionInfo = initRegionInfo();
    initSync();

    document.addEventListener('neuroInsight:regionclick', (e) => {
        const { labelId } = e.detail;
        if (state.currentScanId) {
            window.neuroInsightRegionInfo?.show(state.currentScanId, labelId, state.metricsData);
        }
    });

    document.getElementById("analyticsBtn")
    ?.addEventListener("click", () => {

    window.location.href = "/evaluation";
    });
   
    await loadExistingScans();
}

document.addEventListener('DOMContentLoaded', init);

