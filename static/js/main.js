/**
 * CNN Object Detection — Frontend Logic
 * Handles file upload, detection API calls, and result rendering.
 */

// ── DOM Elements ──
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const previewArea = document.getElementById('preview-area');
const previewImage = document.getElementById('preview-image');
const fileNameEl = document.getElementById('file-name');
const clearBtn = document.getElementById('clear-btn');
const detectBtn = document.getElementById('detect-btn');
const loadingOverlay = document.getElementById('loading-overlay');
const resultsSection = document.getElementById('results-section');
const originalImage = document.getElementById('original-image');
const resultImage = document.getElementById('result-image');
const statCount = document.getElementById('stat-count');
const statTime = document.getElementById('stat-time');
const detectionsList = document.getElementById('detections-list');
const metricsGrid = document.getElementById('metrics-grid');
const comparisonBody = document.getElementById('comparison-body');

// Currently uploaded file info
let currentFilename = null;

// ═══════════════════════════════════════════════
// File Upload Handling
// ═══════════════════════════════════════════════

// Click on drop zone opens file picker
dropZone.addEventListener('click', (e) => {
    if (e.target.id !== 'browse-btn') fileInput.click();
});

// File input change
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) handleFile(e.target.files[0]);
});

// Drag & drop events
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});

// Clear button
clearBtn.addEventListener('click', resetUpload);

/**
 * Handle a selected file: show preview and upload to server.
 */
async function handleFile(file) {
    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp', 'image/webp'];
    if (!validTypes.includes(file.type)) {
        alert('Please upload a valid image file (PNG, JPG, BMP, or WEBP).');
        return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        fileNameEl.textContent = file.name;
        dropZone.classList.add('hidden');
        previewArea.classList.remove('hidden');
    };
    reader.readAsDataURL(file);

    // Upload to server
    const formData = new FormData();
    formData.append('image', file);

    try {
        const response = await fetch('/upload', { method: 'POST', body: formData });
        const data = await response.json();

        if (data.success) {
            currentFilename = data.filename;
            detectBtn.disabled = false;
        } else {
            alert('Upload failed: ' + (data.error || 'Unknown error'));
            resetUpload();
        }
    } catch (err) {
        alert('Upload failed: Network error');
        console.error(err);
        resetUpload();
    }
}

/**
 * Reset the upload state.
 */
function resetUpload() {
    currentFilename = null;
    fileInput.value = '';
    previewArea.classList.add('hidden');
    dropZone.classList.remove('hidden');
    detectBtn.disabled = true;
    resultsSection.classList.add('hidden');
}

// ═══════════════════════════════════════════════
// Object Detection
// ═══════════════════════════════════════════════

detectBtn.addEventListener('click', runDetection);

/**
 * Call the /detect endpoint and render results.
 */
async function runDetection() {
    if (!currentFilename) return;

    // Show loading
    loadingOverlay.classList.remove('hidden');
    detectBtn.disabled = true;

    try {
        const response = await fetch('/detect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: currentFilename })
        });
        const data = await response.json();

        if (data.success) {
            renderResults(data);
        } else {
            alert('Detection failed: ' + (data.error || 'Unknown error'));
        }
    } catch (err) {
        alert('Detection failed: Network error');
        console.error(err);
    } finally {
        loadingOverlay.classList.add('hidden');
        detectBtn.disabled = false;
    }
}

// ═══════════════════════════════════════════════
// Render Results
// ═══════════════════════════════════════════════

/**
 * Render all detection results, metrics, and comparison table.
 */
function renderResults(data) {
    // Show results section with animation
    resultsSection.classList.remove('hidden');
    resultsSection.classList.add('fade-in');

    // Set images (add cache-busting timestamp)
    const ts = Date.now();
    originalImage.src = data.original_image + '?t=' + ts;
    resultImage.src = data.result_image + '?t=' + ts;

    // Summary stats
    statCount.textContent = data.detection_count;
    statTime.textContent = data.inference_time_ms + ' ms';

    // Render detections list
    renderDetections(data.detections);

    // Render metrics
    renderMetrics(data.metrics);

    // Render comparison table
    renderComparison(data.comparison);

    // Scroll to results
    setTimeout(() => {
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
}

/**
 * Render the list of detected objects with confidence bars.
 */
function renderDetections(detections) {
    detectionsList.innerHTML = '';

    if (detections.length === 0) {
        detectionsList.innerHTML = '<div class="no-detections">No objects detected in this image.</div>';
        return;
    }

    detections.forEach((det, idx) => {
        const pct = (det.confidence * 100).toFixed(1);
        const item = document.createElement('div');
        item.className = 'detection-item';
        item.innerHTML = `
            <div class="detection-index">${idx + 1}</div>
            <div class="detection-label">${det.label}</div>
            <div class="confidence-bar-container">
                <div class="confidence-bar" style="width: 0%"></div>
            </div>
            <div class="confidence-value">${pct}%</div>
        `;
        detectionsList.appendChild(item);

        // Animate the bar after a small delay
        setTimeout(() => {
            item.querySelector('.confidence-bar').style.width = pct + '%';
        }, 50 + idx * 80);
    });
}

/**
 * Render the performance metrics cards.
 */
function renderMetrics(metrics) {
    const metricDefs = [
        { key: 'precision',  name: 'Precision',  desc: 'High-confidence ratio' },
        { key: 'recall',     name: 'Recall',      desc: 'Detection coverage' },
        { key: 'f1_score',   name: 'F1 Score',    desc: 'Harmonic mean' },
        { key: 'iou',        name: 'IoU',         desc: 'Bounding box overlap' },
        { key: 'accuracy',   name: 'Accuracy',    desc: 'Confidence proxy' }
    ];

    metricsGrid.innerHTML = '';

    metricDefs.forEach((m) => {
        const val = metrics[m.key];
        const pct = (val * 100).toFixed(1);
        const card = document.createElement('div');
        card.className = 'metric-card';
        card.innerHTML = `
            <div class="metric-name">${m.name}</div>
            <div class="metric-value">${val.toFixed(2)}</div>
            <div class="metric-percent">${pct}% — ${m.desc}</div>
        `;
        metricsGrid.appendChild(card);
    });
}

/**
 * Render the model comparison table with best-value highlighting.
 */
function renderComparison(comparison) {
    comparisonBody.innerHTML = '';

    // Determine best values for each metric column (higher is better, except speed where lower is better)
    const cols = ['precision', 'recall', 'f1_score', 'iou', 'accuracy', 'speed_ms'];
    const bestVals = {};

    cols.forEach((col) => {
        if (col === 'speed_ms') {
            bestVals[col] = Math.min(...comparison.map(m => m[col]));
        } else {
            bestVals[col] = Math.max(...comparison.map(m => m[col]));
        }
    });

    comparison.forEach((model) => {
        const row = document.createElement('tr');

        // Model name cell with badge
        const badgeClass = model.is_live ? 'badge-live' : 'badge-ref';
        const badgeText = model.is_live ? 'LIVE' : 'REF';
        let nameCell = `<td>${model.model}<span class="model-badge ${badgeClass}">${badgeText}</span></td>`;

        // Metric cells with best highlighting
        const metricCols = ['precision', 'recall', 'f1_score', 'iou', 'accuracy'];
        let metricCells = metricCols.map((col) => {
            const isBest = model[col] === bestVals[col];
            return `<td class="${isBest ? 'best' : ''}">${model[col].toFixed(4)}</td>`;
        }).join('');

        // Speed cell (lower is better)
        const isSpeedBest = model.speed_ms === bestVals.speed_ms;
        const speedCell = `<td class="${isSpeedBest ? 'best' : ''}">${model.speed_ms.toFixed(1)}</td>`;

        row.innerHTML = nameCell + metricCells + speedCell;
        comparisonBody.appendChild(row);
    });
}
