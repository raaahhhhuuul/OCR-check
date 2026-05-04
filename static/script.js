const dropZone = document.getElementById("dropZone");
const pdfInput = document.getElementById("pdfInput");
const pickFileBtn = document.getElementById("pickFileBtn");
const convertBtn = document.getElementById("convertBtn");
const statusPanel = document.getElementById("statusPanel");
const progressText = document.getElementById("progressText");
const messageBox = document.getElementById("messageBox");
const outputSection = document.getElementById("outputSection");
const previewContainer = document.getElementById("previewContainer");
const downloadBtn = document.getElementById("downloadBtn");
const selectedFileName = document.getElementById("selectedFileName");
const wordCountText = document.getElementById("wordCountText");

let selectedFile = null;
let pollTimer = null;
let latestDownloadUrl = "";

function setMessage(type, text) {
  messageBox.classList.remove("hidden", "error", "success");
  messageBox.classList.add(type);
  messageBox.textContent = text;
}

function clearMessage() {
  messageBox.classList.add("hidden");
  messageBox.textContent = "";
  messageBox.classList.remove("error", "success");
}

function setBusy(isBusy) {
  convertBtn.disabled = isBusy;
  pickFileBtn.disabled = isBusy;
  statusPanel.classList.toggle("hidden", !isBusy);
}

function resetOutput() {
  outputSection.classList.add("hidden");
  previewContainer.textContent = "";
  wordCountText.textContent = "";
  latestDownloadUrl = "";
}

function validateFile(file) {
  if (!file) {
    return "Please select a PDF file.";
  }

  const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
  if (!isPdf) {
    return "Invalid file type. Please upload a PDF.";
  }

  const maxBytes = 20 * 1024 * 1024;
  if (file.size > maxBytes) {
    return "File is too large. Maximum allowed size is 20MB.";
  }

  return "";
}

function setSelectedFile(file) {
  selectedFile = file;
  selectedFileName.textContent = file ? `Selected: ${file.name}` : "No file selected";
}

async function uploadAndProcess() {
  clearMessage();
  resetOutput();

  const validationError = validateFile(selectedFile);
  if (validationError) {
    setMessage("error", validationError);
    return;
  }

  setBusy(true);
  progressText.textContent = "Uploading PDF...";

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const uploadResponse = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    const uploadData = await uploadResponse.json();
    if (!uploadResponse.ok) {
      throw new Error(uploadData.error || "Upload failed.");
    }

    if (!uploadData.job_id) {
      throw new Error("Server did not return a job id.");
    }

    startStatusPolling(uploadData.job_id);
  } catch (error) {
    setBusy(false);
    setMessage("error", error.message || "Processing request failed.");
  }
}

function startStatusPolling(jobId) {
  if (pollTimer) {
    clearInterval(pollTimer);
  }

  pollTimer = setInterval(async () => {
    try {
      const response = await fetch(`/status/${jobId}`);
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Unable to fetch job status.");
      }

      const current = data.current_page || 0;
      const total = data.total_pages || 0;

      if (total > 0 && current > 0) {
        progressText.textContent = `Processing page ${current} of ${total}...`;
      } else {
        progressText.textContent = data.message || "Working...";
      }

      if (data.status === "failed" || data.done) {
        clearInterval(pollTimer);
        pollTimer = null;
        setBusy(false);
      }

      if (data.status === "failed") {
        setMessage("error", data.message || "Processing failed.");
        return;
      }

      if (data.status === "completed") {
        const preview = data.preview || "";
        previewContainer.textContent = preview;
        outputSection.classList.remove("hidden");
        wordCountText.textContent = data.word_count ? `${data.word_count} words extracted` : "";
        latestDownloadUrl = data.download_url || "";
        setMessage("success", "Success! Notes are ready to preview and download.");
      }
    } catch (error) {
      clearInterval(pollTimer);
      pollTimer = null;
      setBusy(false);
      setMessage("error", error.message || "Error checking processing status.");
    }
  }, 1000);
}

pickFileBtn.addEventListener("click", () => {
  pdfInput.click();
});

pdfInput.addEventListener("change", (event) => {
  const file = event.target.files && event.target.files[0] ? event.target.files[0] : null;
  setSelectedFile(file);
});

convertBtn.addEventListener("click", uploadAndProcess);

downloadBtn.addEventListener("click", () => {
  if (!latestDownloadUrl) {
    setMessage("error", "No generated PDF is available for download yet.");
    return;
  }

  window.location.href = latestDownloadUrl;
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragover");

  const file = event.dataTransfer.files && event.dataTransfer.files[0] ? event.dataTransfer.files[0] : null;
  setSelectedFile(file);
});
