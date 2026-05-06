/**
 * NeuroInsight - Upload Module
 * Handles drag-and-drop and click-to-browse file uploads.
 */

const API_BASE = '';

export function initUpload(onComplete) {
    const zone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('fileInput');
    const progressContainer = document.getElementById('uploadProgress');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');

    zone.addEventListener('click', () => fileInput.click());

    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.classList.add('drag-over');
    });

    zone.addEventListener('dragleave', () => {
        zone.classList.remove('drag-over');
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('drag-over');
        const files = e.dataTransfer.files;
        if (files.length > 0) uploadFile(files[0]);
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            uploadFile(fileInput.files[0]);
            fileInput.value = '';
        }
    });

    async function uploadFile(file) {
        if (!file.name.endsWith('.nii') && !file.name.endsWith('.nii.gz') && !file.name.endsWith('.gz')) {
            alert('Please upload a NIfTI file (.nii or .nii.gz)');
            return;
        }

        zone.style.display = 'none';
        progressContainer.style.display = 'block';
        progressFill.style.width = '0%';
        progressFill.classList.add('indeterminate');
        progressText.textContent = 'Uploading scan...';

        const formData = new FormData();
        formData.append('file', file);

        try {
            progressText.textContent = 'Processing... (segmentation + 3D reconstruction)';

            const response = await fetch(`${API_BASE}/api/upload`, {
                method: 'POST',
                body: formData,
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Upload failed');
            }

            progressFill.classList.remove('indeterminate');
            progressFill.style.width = '100%';
            progressText.textContent = 'Complete!';

            setTimeout(() => {
                zone.style.display = 'block';
                progressContainer.style.display = 'none';
            }, 1500);

            if (onComplete) onComplete(data);

        } catch (err) {
            progressFill.classList.remove('indeterminate');
            progressFill.style.width = '0%';
            progressText.textContent = `Error: ${err.message}`;
            progressText.style.color = '#ef4444';

            setTimeout(() => {
                zone.style.display = 'block';
                progressContainer.style.display = 'none';
                progressText.style.color = '';
            }, 3000);
        }
    }
}