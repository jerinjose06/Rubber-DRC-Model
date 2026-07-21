document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadContent = document.querySelector('.upload-content');
    const imagePreview = document.getElementById('image-preview');
    const removeBtn = document.getElementById('remove-btn');
    const predictBtn = document.getElementById('predict-btn');
    const btnText = document.querySelector('.btn-text');
    const spinner = document.querySelector('.spinner');
    
    const resultArea = document.getElementById('result-area');
    const predictionValue = document.getElementById('prediction-value');
    
    const errorArea = document.getElementById('error-area');
    const errorMessage = document.getElementById('error-message');

    let currentFile = null;

    // Handle Drag and Drop
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.remove('dragover');
        }, false);
    });

    dropZone.addEventListener('drop', handleDrop, false);
    
    // Handle Click Upload
    dropZone.addEventListener('click', (e) => {
        if(e.target !== removeBtn && !removeBtn.contains(e.target)) {
            fileInput.click();
        }
    });

    // Handle Keyboard Upload
    dropZone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            if(e.target !== removeBtn && !removeBtn.contains(e.target)) {
                fileInput.click();
            }
        }
    });

    fileInput.addEventListener('change', function() {
        if (this.files && this.files[0]) {
            handleFile(this.files[0]);
        }
    });

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files[0]) {
            handleFile(files[0]);
        }
    }

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            showError("Please upload an image file.");
            return;
        }

        currentFile = file;
        
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.style.display = 'block';
            uploadContent.style.display = 'none';
            removeBtn.style.display = 'flex';
            predictBtn.disabled = false;
            
            // Hide previous results/errors
            resultArea.classList.add('hidden');
            errorArea.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetUI();
    });

    function resetUI() {
        currentFile = null;
        fileInput.value = '';
        imagePreview.src = '#';
        imagePreview.style.display = 'none';
        uploadContent.style.display = 'block';
        removeBtn.style.display = 'none';
        predictBtn.disabled = true;
        resultArea.classList.add('hidden');
        errorArea.classList.add('hidden');
    }

    function showError(message) {
        errorMessage.textContent = message;
        errorArea.classList.remove('hidden');
        resultArea.classList.add('hidden');
    }

    // Handle Prediction API Call
    predictBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // Set Loading State
        predictBtn.disabled = true;
        btnText.style.display = 'none';
        spinner.style.display = 'block';
        resultArea.classList.add('hidden');
        errorArea.classList.add('hidden');

        const formData = new FormData();
        formData.append('file', currentFile); // Ensure the key matches your backend

        try {
            // Assuming the prediction endpoint is /predict on the same host
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errText = await response.text();
                throw new Error(`Server Error: ${response.status}`);
            }

            const data = await response.json();
            
            // Adjust this based on your API response structure
            // e.g. { "drc": 35.2, "prediction": "35.2%" }
            const drcValue = data.drc !== undefined ? data.drc : 
                           (data.prediction !== undefined ? data.prediction : "Unknown");
                           
            let displayValue = String(drcValue);
            if (!displayValue.includes('%') && !isNaN(parseFloat(displayValue))) {
                displayValue = parseFloat(displayValue).toFixed(2) + '%';
            }
            
            predictionValue.textContent = displayValue;
            resultArea.classList.remove('hidden');

        } catch (err) {
            console.error("Prediction Error:", err);
            showError(err.message || "An error occurred during prediction.");
        } finally {
            // Reset Loading State
            predictBtn.disabled = false;
            btnText.style.display = 'block';
            spinner.style.display = 'none';
        }
    });
});
