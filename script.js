const uploadForm = document.getElementById('upload-form');
const imageUpload = document.getElementById('image-upload');
const uploadButton = document.getElementById('upload-button');
const resultContainer = document.getElementById('result-container');
const predictedDisease = document.getElementById('predicted-disease');
const confidenceLevel = document.getElementById('confidence-level');

uploadButton.addEventListener('click', (e) => {
	e.preventDefault();
	const formData = new FormData();
	formData.append('image', imageUpload.files[0]);

	fetch('/predict', {
		method: 'POST',
		body: formData,
	})
	.then((response) => response.json())
	.then((data) => {
		predictedDisease.textContent = `Predicted Disease: ${data.predicted_disease}`;
		confidenceLevel.textContent = `Confidence Level: ${data.confidence_level}`;
		resultContainer.style.display = 'block';
	})
	.catch((error) => console.error(error));
});