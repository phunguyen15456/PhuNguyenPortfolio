(() => {
    "use strict";

    const MODEL_URL = "./models/best_mask_model.onnx";
    const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
    const INPUT_SIZE = 640;

    const CLASS_META = {
        0: { raw: "with_mask", display: "Đeo khẩu trang", color: "#16a34a" },
        1: { raw: "without_mask", display: "Không đeo khẩu trang", color: "#dc2626" },
    };
    const DEFAULT_META = { raw: "unknown", display: "Khác", color: "#d97706" };

    // DOM elements
    const els = {
        dropzone: document.getElementById("md-dropzone"),
        fileInput: document.getElementById("md-file-input"),
        pickBtn: document.getElementById("md-pick-btn"),
        webcamBtn: document.getElementById("md-webcam-btn"),
        captureBtn: document.getElementById("md-capture-btn"),
        stopCamBtn: document.getElementById("md-stop-cam-btn"),
        webcamWrap: document.getElementById("md-webcam-wrap"),
        video: document.getElementById("md-video"),
        loadModelBtn: document.getElementById("md-load-model-btn"),
        clearBtn: document.getElementById("md-clear-btn"),
        downloadBtn: document.getElementById("md-download-btn"),
        confSlider: document.getElementById("md-conf"),
        confValue: document.getElementById("md-conf-val"),
        iouSlider: document.getElementById("md-iou"),
        iouValue: document.getElementById("md-iou-val"),
        progressWrap: document.getElementById("md-progress-wrap"),
        progressBar: document.getElementById("md-progress-bar"),
        progressText: document.getElementById("md-progress-text"),
        status: document.getElementById("md-status"),
        canvas: document.getElementById("md-canvas"),
        canvasPlaceholder: document.getElementById("md-canvas-placeholder"),
        statTotal: document.getElementById("md-stat-total"),
        statMask: document.getElementById("md-stat-mask"),
        statNoMask: document.getElementById("md-stat-nomask"),
        statRatio: document.getElementById("md-stat-ratio"),
        statTime: document.getElementById("md-stat-time"),
        tableBody: document.getElementById("md-table-body"),
        emptyRow: document.getElementById("md-empty-row"),
    };

    if (!els.dropzone || !els.canvas) return;

    let session = null;
    let sessionPromise = null;
    let mediaStream = null;
    let isRunning = false;

    // Cache last inference state for instant slider re-filtering
    let lastState = null; // { image, srcW, srcH, meta, outputData, dims, inferMs, fileName }

    function setStatus(message, type = "info") {
        els.status.textContent = message;
        els.status.className = `md-status md-status-${type}`;
    }

    function setProgress(percent, text) {
        els.progressWrap.hidden = false;
        const clamped = Math.max(0, Math.min(100, Math.round(percent)));
        els.progressBar.style.width = `${clamped}%`;
        els.progressText.textContent = text;
    }

    function hideProgress() {
        els.progressWrap.hidden = true;
    }

    function configureOrt() {
        if (typeof ort === "undefined") {
            throw new Error("Không tải được thư viện ONNX Runtime Web từ CDN.");
        }
        ort.env.wasm.wasmPaths = ORT_WASM_CDN;
        // GitHub Pages has no COOP/COEP headers for SharedArrayBuffer
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
    }

    async function fetchModelWithProgress(url) {
        setProgress(0, "Đang kết nối tải model YOLO26s...");
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`Không thể tải model (${response.status} ${response.statusText}).`);
        }

        const totalBytes = parseInt(response.headers.get("content-length") || "0", 10);
        if (!response.body || !totalBytes) {
            const buf = new Uint8Array(await response.arrayBuffer());
            setProgress(100, `Đã tải ${(buf.byteLength / (1024 * 1024)).toFixed(1)} MB.`);
            return buf;
        }

        const reader = response.body.getReader();
        const chunks = [];
        let received = 0;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
            received += value.byteLength;
            const pct = (received / totalBytes) * 100;
            setProgress(
                pct,
                `Đang tải model: ${(received / (1024 * 1024)).toFixed(1)} / ${(totalBytes / (1024 * 1024)).toFixed(1)} MB (${Math.round(pct)}%)`
            );
        }

        const merged = new Uint8Array(received);
        let offset = 0;
        for (const chunk of chunks) {
            merged.set(chunk, offset);
            offset += chunk.byteLength;
        }
        return merged;
    }

    async function ensureSession() {
        if (session) return session;
        if (sessionPromise) return sessionPromise;

        sessionPromise = (async () => {
            try {
                configureOrt();
                setStatus("Đang tải model YOLO26s (~36 MB, chỉ tải 1 lần đầu)...", "info");
                els.loadModelBtn.disabled = true;

                const modelBytes = await fetchModelWithProgress(MODEL_URL);
                setProgress(100, "Đang khởi tạo ONNX Runtime Web (WASM)...");
                setStatus("Đang khởi tạo phiên suy luận trên trình duyệt...", "info");

                session = await ort.InferenceSession.create(modelBytes, {
                    executionProviders: ["wasm"],
                    graphOptimizationLevel: "all",
                });

                hideProgress();
                els.loadModelBtn.textContent = "✓ Model đã sẵn sàng";
                els.loadModelBtn.disabled = true;
                setStatus("Model YOLO26s đã sẵn sàng. Hãy kéo-thả, dán (Ctrl+V) hoặc chụp ảnh!", "success");
                return session;
            } catch (err) {
                hideProgress();
                els.loadModelBtn.disabled = false;
                els.loadModelBtn.textContent = "Tải lại model";
                sessionPromise = null;
                setStatus(`Lỗi tải model: ${err.message}`, "error");
                throw err;
            }
        })();

        return sessionPromise;
    }

    /**
     * Ultralytics-compatible letterbox resize to 640x640 with RGB(114, 114, 114) padding,
     * converted into a CHW Float32Array normalized to [0, 1].
     */
    function preprocessLetterbox(image, srcW, srcH) {
        const scale = Math.min(INPUT_SIZE / srcW, INPUT_SIZE / srcH);
        const newW = Math.round(srcW * scale);
        const newH = Math.round(srcH * scale);
        const padX = (INPUT_SIZE - newW) / 2;
        const padY = (INPUT_SIZE - newH) / 2;
        const left = Math.round(padX - 0.1);
        const top = Math.round(padY - 0.1);

        const offscreen = document.createElement("canvas");
        offscreen.width = INPUT_SIZE;
        offscreen.height = INPUT_SIZE;
        const ctx = offscreen.getContext("2d", { willReadFrequently: true });

        ctx.fillStyle = "rgb(114, 114, 114)";
        ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
        ctx.drawImage(image, 0, 0, srcW, srcH, left, top, newW, newH);

        const rgba = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
        const area = INPUT_SIZE * INPUT_SIZE;
        const chw = new Float32Array(3 * area);

        for (let i = 0; i < area; i++) {
            const p = i * 4;
            chw[i] = rgba[p] / 255;
            chw[area + i] = rgba[p + 1] / 255;
            chw[2 * area + i] = rgba[p + 2] / 255;
        }

        return {
            tensor: new ort.Tensor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]),
            meta: { scale, padX: left, padY: top, srcW, srcH },
        };
    }

    function iou(a, b) {
        const ix1 = Math.max(a.x1, b.x1);
        const iy1 = Math.max(a.y1, b.y1);
        const ix2 = Math.min(a.x2, b.x2);
        const iy2 = Math.min(a.y2, b.y2);
        const iw = Math.max(0, ix2 - ix1);
        const ih = Math.max(0, iy2 - iy1);
        const inter = iw * ih;
        if (inter <= 0) return 0;
        const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
        const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
        return inter / (areaA + areaB - inter + 1e-6);
    }

    function classAwareNMS(candidates, iouThreshold) {
        const sorted = candidates.slice().sort((a, b) => b.conf - a.conf);
        const kept = [];
        for (const cand of sorted) {
            let suppressed = false;
            for (const prev of kept) {
                if (prev.clsId === cand.clsId && iou(prev, cand) > iouThreshold) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) kept.push(cand);
        }
        return kept;
    }

    function clampBox(x1, y1, x2, y2, meta) {
        const ox1 = Math.max(0, Math.min(meta.srcW, (x1 - meta.padX) / meta.scale));
        const oy1 = Math.max(0, Math.min(meta.srcH, (y1 - meta.padY) / meta.scale));
        const ox2 = Math.max(0, Math.min(meta.srcW, (x2 - meta.padX) / meta.scale));
        const oy2 = Math.max(0, Math.min(meta.srcH, (y2 - meta.padY) / meta.scale));
        return { x1: ox1, y1: oy1, x2: ox2, y2: oy2 };
    }

    /**
     * Decode both:
     *  - YOLO26s end2end NMS-free output: [1, 300, 6] => [x1, y1, x2, y2, score, class_id]
     *  - Standard YOLO raw output:       [1, 4+C, N]  => [cx, cy, w, h, cls0, cls1, ...]
     */
    function decodeDetections(data, dims, meta, confThreshold, iouThreshold) {
        const candidates = [];

        if (dims.length === 3 && dims[2] === 6) {
            // End-to-end format: [1, numDet, 6]
            const numDet = dims[1];
            for (let i = 0; i < numDet; i++) {
                const base = i * 6;
                const score = data[base + 4];
                if (score < confThreshold) continue;
                const clsId = Math.round(data[base + 5]);
                const box = clampBox(data[base], data[base + 1], data[base + 2], data[base + 3], meta);
                if (box.x2 - box.x1 < 2 || box.y2 - box.y1 < 2) continue;
                const info = CLASS_META[clsId] || { ...DEFAULT_META, raw: String(clsId), display: `Class ${clsId}` };
                candidates.push({
                    clsId,
                    raw: info.raw,
                    display: info.display,
                    color: info.color,
                    conf: score,
                    ...box,
                });
            }
        } else if (dims.length === 3 && dims[1] >= 5) {
            // Standard transposed format: [1, 4 + numClasses, numAnchors]
            const numChannels = dims[1];
            const numAnchors = dims[2];
            const numClasses = numChannels - 4;

            for (let i = 0; i < numAnchors; i++) {
                let bestScore = -1;
                let bestCls = -1;
                for (let c = 0; c < numClasses; c++) {
                    const s = data[(4 + c) * numAnchors + i];
                    if (s > bestScore) {
                        bestScore = s;
                        bestCls = c;
                    }
                }
                if (bestScore < confThreshold) continue;

                const cx = data[i];
                const cy = data[numAnchors + i];
                const bw = data[2 * numAnchors + i];
                const bh = data[3 * numAnchors + i];
                const box = clampBox(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, meta);
                if (box.x2 - box.x1 < 2 || box.y2 - box.y1 < 2) continue;
                const info = CLASS_META[bestCls] || { ...DEFAULT_META, raw: String(bestCls), display: `Class ${bestCls}` };
                candidates.push({
                    clsId: bestCls,
                    raw: info.raw,
                    display: info.display,
                    color: info.color,
                    conf: bestScore,
                    ...box,
                });
            }
        } else {
            throw new Error(`Định dạng output model không được hỗ trợ: [${dims.join(", ")}]`);
        }

        return classAwareNMS(candidates, iouThreshold);
    }

    function drawDetections(image, srcW, srcH, detections) {
        const canvas = els.canvas;
        canvas.width = srcW;
        canvas.height = srcH;
        const ctx = canvas.getContext("2d");

        ctx.clearRect(0, 0, srcW, srcH);
        ctx.drawImage(image, 0, 0, srcW, srcH);

        const baseSize = Math.min(srcW, srcH);
        const fontSize = Math.max(14, Math.round(baseSize * 0.028));
        const lineWidth = Math.max(2, Math.round(baseSize * 0.005));
        const padX = Math.max(6, Math.round(fontSize * 0.42));
        const padY = Math.max(4, Math.round(fontSize * 0.28));

        ctx.font = `600 ${fontSize}px "Segoe UI", Tahoma, sans-serif`;
        ctx.textBaseline = "top";

        for (const det of detections) {
            const x1 = Math.round(det.x1);
            const y1 = Math.round(det.y1);
            const w = Math.max(1, Math.round(det.x2 - det.x1));
            const h = Math.max(1, Math.round(det.y2 - det.y1));

            // Bounding box
            ctx.strokeStyle = det.color;
            ctx.lineWidth = lineWidth;
            ctx.strokeRect(x1, y1, w, h);

            // Label pill
            const label = `${det.display} ${Math.round(det.conf * 100)}%`;
            const metrics = ctx.measureText(label);
            const pillW = Math.ceil(metrics.width + padX * 2);
            const pillH = Math.ceil(fontSize + padY * 2);

            const pillX = Math.max(0, Math.min(x1, srcW - pillW));
            const pillY = y1 - pillH >= 0 ? y1 - pillH : Math.min(Math.max(0, y1), Math.max(0, srcH - pillH));

            ctx.fillStyle = det.color;
            ctx.beginPath();
            if (typeof ctx.roundRect === "function") {
                ctx.roundRect(pillX, pillY, pillW, pillH, 4);
            } else {
                ctx.rect(pillX, pillY, pillW, pillH);
            }
            ctx.fill();

            ctx.fillStyle = "#ffffff";
            ctx.fillText(label, pillX + padX, pillY + padY);
        }

        els.canvas.hidden = false;
        els.canvasPlaceholder.hidden = true;
        els.downloadBtn.disabled = false;
    }

    function updateSummaryAndTable(detections, inferMs) {
        const total = detections.length;
        const withMask = detections.filter((d) => d.raw === "with_mask").length;
        const withoutMask = detections.filter((d) => d.raw === "without_mask").length;
        const ratio = total > 0 ? `${((withMask / total) * 100).toFixed(1)}%` : "—";

        els.statTotal.textContent = String(total);
        els.statMask.textContent = String(withMask);
        els.statNoMask.textContent = String(withoutMask);
        els.statRatio.textContent = ratio;
        els.statTime.textContent = `${inferMs.toFixed(0)} ms`;

        els.tableBody.innerHTML = "";
        if (total === 0) {
            const tr = document.createElement("tr");
            tr.innerHTML = `<td colspan="5" class="md-empty-cell">Không phát hiện khuôn mặt nào ở ngưỡng độ tin cậy hiện tại. Hãy thử giảm thanh Confidence.</td>`;
            els.tableBody.appendChild(tr);
            return;
        }

        detections.forEach((d, idx) => {
            const tr = document.createElement("tr");
            const badgeClass = d.raw === "with_mask" ? "md-badge-mask" : d.raw === "without_mask" ? "md-badge-nomask" : "md-badge-other";
            const coords = `(${Math.round(d.x1)}, ${Math.round(d.y1)}, ${Math.round(d.x2)}, ${Math.round(d.y2)})`;
            tr.innerHTML = `
                <td>${idx + 1}</td>
                <td><span class="md-badge ${badgeClass}">${d.display}</span></td>
                <td><code>${d.raw}</code></td>
                <td>${(d.conf * 100).toFixed(1)}%</td>
                <td><code>${coords}</code></td>
            `;
            els.tableBody.appendChild(tr);
        });
    }

    function renderFromCache() {
        if (!lastState) return;
        const conf = parseFloat(els.confSlider.value);
        const iouThr = parseFloat(els.iouSlider.value);
        const detections = decodeDetections(lastState.outputData, lastState.dims, lastState.meta, conf, iouThr);
        drawDetections(lastState.image, lastState.srcW, lastState.srcH, detections);
        updateSummaryAndTable(detections, lastState.inferMs);
        setStatus(
            `Hoàn tất nhận diện (${lastState.inferMs.toFixed(0)} ms): phát hiện ${detections.length} đối tượng (Confidence ≥ ${conf.toFixed(2)}, IoU ≤ ${iouThr.toFixed(2)}).`,
            "success"
        );
    }

    async function processImageElement(image, srcW, srcH, fileName = "result") {
        if (isRunning) return;
        isRunning = true;

        try {
            const activeSession = await ensureSession();
            setStatus("Đang nhận diện khẩu trang trên ảnh...", "info");

            // Give browser a paint frame before synchronous WASM work
            await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));

            const t0 = performance.now();
            const { tensor, meta } = preprocessLetterbox(image, srcW, srcH);
            const inputName = activeSession.inputNames[0];
            const outputName = activeSession.outputNames[0];
            const outputs = await activeSession.run({ [inputName]: tensor });
            const outputTensor = outputs[outputName];
            const inferMs = performance.now() - t0;

            lastState = {
                image,
                srcW,
                srcH,
                meta,
                outputData: Float32Array.from(outputTensor.data),
                dims: Array.from(outputTensor.dims),
                inferMs,
                fileName,
            };

            renderFromCache();
        } catch (err) {
            console.error("[MaskDetector]", err);
            setStatus(`Lỗi khi nhận diện: ${err.message}`, "error");
        } finally {
            isRunning = false;
        }
    }

    function loadFileAndDetect(file) {
        if (!file) return;
        if (!file.type || !file.type.startsWith("image/")) {
            setStatus("Vui lòng chọn đúng tệp hình ảnh (JPG, PNG, WEBP...).", "error");
            return;
        }

        const readerUrl = URL.createObjectURL(file);
        const img = new Image();
        img.onload = async () => {
            try {
                const baseName = (file.name || "mask-result").replace(/\.[^/.]+$/, "");
                await processImageElement(img, img.naturalWidth, img.naturalHeight, baseName);
            } finally {
                URL.revokeObjectURL(readerUrl);
            }
        };
        img.onerror = () => {
            URL.revokeObjectURL(readerUrl);
            setStatus("Không thể đọc tệp ảnh này. Hãy thử một ảnh khác.", "error");
        };
        img.src = readerUrl;
    }

    function stopWebcam() {
        if (mediaStream) {
            mediaStream.getTracks().forEach((t) => t.stop());
            mediaStream = null;
        }
        els.video.srcObject = null;
        els.webcamWrap.hidden = true;
        els.webcamBtn.textContent = "📷 Mở Webcam";
    }

    async function toggleWebcam() {
        if (mediaStream) {
            stopWebcam();
            return;
        }
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setStatus("Trình duyệt hoặc thiết bị này không hỗ trợ mở Webcam.", "error");
            return;
        }
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
                audio: false,
            });
            els.video.srcObject = mediaStream;
            await els.video.play();
            els.webcamWrap.hidden = false;
            els.webcamBtn.textContent = "✕ Đóng Webcam";
            setStatus("Webcam đã mở. Bấm \"Chụp & Nhận diện\" để phân tích khung hình.", "info");
        } catch (err) {
            stopWebcam();
            setStatus(`Không thể truy cập Webcam: ${err.message}`, "error");
        }
    }

    async function captureFromWebcam() {
        if (!mediaStream || !els.video.videoWidth) {
            setStatus("Webcam chưa sẵn sàng, hãy thử lại.", "error");
            return;
        }
        const snap = document.createElement("canvas");
        snap.width = els.video.videoWidth;
        snap.height = els.video.videoHeight;
        snap.getContext("2d").drawImage(els.video, 0, 0, snap.width, snap.height);
        stopWebcam();
        await processImageElement(snap, snap.width, snap.height, "webcam-mask");
    }

    function clearAll() {
        stopWebcam();
        lastState = null;
        els.fileInput.value = "";
        els.canvas.hidden = true;
        els.canvas.width = 0;
        els.canvas.height = 0;
        els.canvasPlaceholder.hidden = false;
        els.downloadBtn.disabled = true;
        els.statTotal.textContent = "—";
        els.statMask.textContent = "—";
        els.statNoMask.textContent = "—";
        els.statRatio.textContent = "—";
        els.statTime.textContent = "—";
        els.tableBody.innerHTML = `<tr id="md-empty-row"><td colspan="5" class="md-empty-cell">Chưa có dữ liệu. Hãy tải một ảnh lên để xem kết quả.</td></tr>`;
        setStatus(
            session
                ? "Đã xóa ảnh. Model vẫn sẵn sàng cho ảnh tiếp theo!"
                : "Chưa tải model. Model (~36 MB) sẽ tự động tải khi bạn chọn ảnh đầu tiên.",
            "info"
        );
    }

    // Event bindings
    els.pickBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        els.fileInput.click();
    });

    els.dropzone.addEventListener("click", () => els.fileInput.click());

    els.dropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            els.fileInput.click();
        }
    });

    els.fileInput.addEventListener("change", () => {
        if (els.fileInput.files && els.fileInput.files[0]) {
            loadFileAndDetect(els.fileInput.files[0]);
        }
    });

    ["dragenter", "dragover"].forEach((evtName) => {
        els.dropzone.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            els.dropzone.classList.add("md-dragover");
        });
    });

    ["dragleave", "drop"].forEach((evtName) => {
        els.dropzone.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            els.dropzone.classList.remove("md-dragover");
        });
    });

    els.dropzone.addEventListener("drop", (e) => {
        const files = e.dataTransfer?.files;
        if (files && files[0]) {
            loadFileAndDetect(files[0]);
        }
    });

    // Clipboard paste (Ctrl+V) anywhere on page when not typing in an input
    document.addEventListener("paste", (e) => {
        const items = e.clipboardData?.items;
        if (!items) return;
        for (const item of items) {
            if (item.type && item.type.startsWith("image/")) {
                const file = item.getAsFile();
                if (file) {
                    loadFileAndDetect(file);
                    document.getElementById("mask-detector")?.scrollIntoView({ behavior: "smooth", block: "start" });
                    break;
                }
            }
        }
    });

    els.confSlider.addEventListener("input", () => {
        els.confValue.textContent = parseFloat(els.confSlider.value).toFixed(2);
        if (lastState) renderFromCache();
    });

    els.iouSlider.addEventListener("input", () => {
        els.iouValue.textContent = parseFloat(els.iouSlider.value).toFixed(2);
        if (lastState) renderFromCache();
    });

    els.loadModelBtn.addEventListener("click", () => {
        ensureSession().catch(() => {});
    });

    els.webcamBtn.addEventListener("click", toggleWebcam);
    els.captureBtn.addEventListener("click", captureFromWebcam);
    els.stopCamBtn.addEventListener("click", stopWebcam);
    els.clearBtn.addEventListener("click", clearAll);

    els.downloadBtn.addEventListener("click", () => {
        if (!lastState) return;
        const link = document.createElement("a");
        link.download = `${lastState.fileName || "mask-result"}-detected.png`;
        link.href = els.canvas.toDataURL("image/png");
        link.click();
    });
})();
