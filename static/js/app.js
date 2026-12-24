/**
 * Client-side interaction for Upload Preview, Audio Duration Inspection, and Chart.js visualizations.
 */

document.addEventListener("DOMContentLoaded", () => {
  initUploadPreview();
  initResultsChart();
  initEvaluationCharts();
});

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** idx).toFixed(2)} ${units[idx]}`;
}

function initUploadPreview() {
  const dropzone = document.getElementById("audio-dropzone");
  const fileInput = document.getElementById("audio-file-input");
  const previewCard = document.getElementById("upload-preview-card");
  const fileNameEl = document.getElementById("preview-filename");
  const fileSizeEl = document.getElementById("preview-filesize");
  const fileDurationEl = document.getElementById("preview-duration");
  const audioPlayer = document.getElementById("preview-audio-player");
  const analyzeBtn = document.getElementById("analyze-submit-btn");
  const uploadForm = document.getElementById("upload-analyze-form");
  const loadingState = document.getElementById("analyze-loading-state");

  if (!dropzone || !fileInput) return;

  let currentObjectUrl = null;

  const handleSelectedFile = (file) => {
    if (!file) return;
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
    }
    currentObjectUrl = URL.createObjectURL(file);

    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);
    fileDurationEl.textContent = "Inspecting...";
    audioPlayer.src = currentObjectUrl;
    previewCard.hidden = false;
    if (analyzeBtn) {
      analyzeBtn.disabled = false;
    }

    audioPlayer.onloadedmetadata = () => {
      if (Number.isFinite(audioPlayer.duration)) {
        fileDurationEl.textContent = `${audioPlayer.duration.toFixed(2)} s`;
      } else {
        fileDurationEl.textContent = "Detected on server";
      }
    };
    audioPlayer.onerror = () => {
      fileDurationEl.textContent = "Browser preview unavailable (server will decode)";
    };
  };

  fileInput.addEventListener("change", (event) => {
    const target = event.target;
    if (target.files && target.files.length > 0) {
      handleSelectedFile(target.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      fileInput.files = files;
      handleSelectedFile(files[0]);
    }
  });

  if (uploadForm && analyzeBtn && loadingState) {
    uploadForm.addEventListener("submit", () => {
      analyzeBtn.disabled = true;
      loadingState.hidden = false;
    });
  }
}

function initResultsChart() {
  const canvas = document.getElementById("emotion-probability-chart");
  const dataScript = document.getElementById("emotion-probabilities-data");
  if (!canvas || !dataScript || typeof Chart === "undefined") return;

  const probabilities = JSON.parse(dataScript.textContent || "[]");
  if (!probabilities.length) return;

  new Chart(canvas, {
    type: "bar",
    data: {
      labels: probabilities.map((item) => item.label),
      datasets: [
        {
          label: "Confidence (%)",
          data: probabilities.map((item) => item.probability),
          backgroundColor: probabilities.map((item) => `${item.color}cc`),
          borderColor: probabilities.map((item) => item.color),
          borderWidth: 1.5,
          borderRadius: 8,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#0f172a",
          borderColor: "#475569",
          borderWidth: 1,
          callbacks: {
            label: (ctx) => ` ${ctx.parsed.x.toFixed(2)}%`,
          },
        },
      },
      scales: {
        x: {
          min: 0,
          max: 100,
          grid: { color: "rgba(148, 163, 184, 0.12)" },
          ticks: {
            color: "#cbd5e1",
            callback: (val) => `${val}%`,
          },
        },
        y: {
          grid: { display: false },
          ticks: {
            color: "#f8fafc",
            font: { weight: "600" },
          },
        },
      },
    },
  });
}

function initEvaluationCharts() {
  const accCanvas = document.getElementById("eval-accuracy-chart");
  const lossCanvas = document.getElementById("eval-loss-chart");
  const historyScript = document.getElementById("eval-history-data");
  if (!accCanvas || !lossCanvas || !historyScript || typeof Chart === "undefined") return;

  const history = JSON.parse(historyScript.textContent || "{}");
  const acc = history.accuracy || [];
  const valAcc = history.val_accuracy || [];
  const loss = history.loss || [];
  const valLoss = history.val_loss || [];
  if (!acc.length) return;

  const epochs = acc.map((_, idx) => `Ep ${idx + 1}`);
  const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        labels: { color: "#e2e8f0" },
      },
    },
    scales: {
      x: {
        grid: { color: "rgba(148, 163, 184, 0.1)" },
        ticks: { color: "#94a3b8", maxTicksLimit: 10 },
      },
      y: {
        grid: { color: "rgba(148, 163, 184, 0.12)" },
        ticks: { color: "#cbd5e1" },
      },
    },
  };

  new Chart(accCanvas, {
    type: "line",
    data: {
      labels: epochs,
      datasets: [
        {
          label: "Train Accuracy",
          data: acc.map((v) => +(v * 100).toFixed(2)),
          borderColor: "#818cf8",
          backgroundColor: "rgba(129, 140, 248, 0.15)",
          tension: 0.3,
          fill: false,
        },
        {
          label: "Validation Accuracy",
          data: valAcc.map((v) => +(v * 100).toFixed(2)),
          borderColor: "#22d3ee",
          backgroundColor: "rgba(34, 211, 238, 0.15)",
          tension: 0.3,
          fill: false,
        },
      ],
    },
    options: {
      ...commonOptions,
      scales: {
        ...commonOptions.scales,
        y: {
          ...commonOptions.scales.y,
          min: 0,
          max: 100,
          ticks: {
            color: "#cbd5e1",
            callback: (val) => `${val}%`,
          },
        },
      },
    },
  });

  new Chart(lossCanvas, {
    type: "line",
    data: {
      labels: epochs,
      datasets: [
        {
          label: "Train Loss",
          data: loss.map((v) => +v.toFixed(4)),
          borderColor: "#c084fc",
          tension: 0.3,
          fill: false,
        },
        {
          label: "Validation Loss",
          data: valLoss.map((v) => +v.toFixed(4)),
          borderColor: "#f472b6",
          tension: 0.3,
          fill: false,
        },
      ],
    },
    options: commonOptions,
  });
}
