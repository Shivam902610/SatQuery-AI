
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function analyzeImages(imageA, imageB, query) {
  const formData = new FormData();

  formData.append("image_a", imageA);
  formData.append("image_b", imageB);
  formData.append("query", query);

  const response = await fetch(`${API_URL}/analyze`, {
    method: "POST",
    body: formData,
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Analysis failed. Please try again.");
  }

  return data;
}

export async function detectBuildings(image) {
  const formData = new FormData();
  formData.append("image", image);

  const response = await fetch(`${API_URL}/detect-buildings`, {
    method: "POST",
    body: formData,
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Building detection failed.");
  }

  return data;
}

export async function detectBuildingChanges(imageBefore, imageAfter) {
  const formData = new FormData();

  formData.append("image_before", imageBefore);
  formData.append("image_after", imageAfter);

  const response = await fetch(`${API_URL}/building-change-detection`, {
    method: "POST",
    body: formData,
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Building change detection failed.");
  }

  return data;
}
