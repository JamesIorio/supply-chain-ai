const form = document.querySelector("#prediction-form");
const button = document.querySelector("#submit-button");
const message = document.querySelector("#form-message");
const historyList = document.querySelector("#history-list");
const historyEmpty = document.querySelector("#history-empty");
const clearHistoryButton = document.querySelector("#clear-history-button");
const HISTORY_STORAGE_KEY = "supply-chain-ai-dashboard-predictions-v1";
const MAX_SAVED_PREDICTIONS = 25;
const API_BASE_URL = "https://supply-chain-ai-g28v.onrender.com";

const detailLabels = {
  scheduled_shipping_days: "Scheduled shipping days",
  shipping_mode: "Shipping mode",
  category_name: "Product category",
  department_name: "Department",
  quantity: "Item quantity",
  product_price: "Product price",
  discount_rate: "Discount rate",
  order_country: "Order country",
  order_region: "Order region",
  market: "Market",
  order_datetime: "Order date and time",
  order_state: "Order state",
  order_city: "Order city"
};

function readSavedPredictions() {
  try {
    const saved = JSON.parse(localStorage.getItem(HISTORY_STORAGE_KEY) || "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function renderHistory() {
  const predictions = readSavedPredictions();
  historyList.replaceChildren();
  historyEmpty.hidden = predictions.length > 0;

  for (const prediction of predictions) {
    const item = document.createElement("li");
    item.className = "history-item";

    const heading = document.createElement("div");
    heading.className = "history-item-heading";

    const outcome = document.createElement("strong");
    outcome.className = prediction.predicted_is_late
      ? "history-outcome late"
      : "history-outcome ontime";
    outcome.textContent = prediction.predicted_is_late
      ? `Likely late (${(prediction.late_probability * 100).toFixed(1)}%)`
      : `Likely on time (${(prediction.late_probability * 100).toFixed(1)}%)`;

    const savedAt = document.createElement("time");
    savedAt.dateTime = prediction.created_at;
    savedAt.textContent = new Intl.DateTimeFormat(undefined, {
      dateStyle: "medium",
      timeStyle: "short"
    }).format(new Date(prediction.created_at));
    heading.append(outcome, savedAt);

    const detailsSummary = document.createElement("p");
    const order = prediction.features;
    detailsSummary.textContent = [
      order.shipping_mode,
      order.category_name,
      `${order.quantity} item${order.quantity === 1 ? "" : "s"}`,
      `${order.order_city}, ${order.order_state}`
    ].join(" · ");

    const details = document.createElement("details");
    const detailsToggle = document.createElement("summary");
    detailsToggle.textContent = "View order details";
    const definitionList = document.createElement("dl");
    definitionList.className = "history-details";

    for (const [key, label] of Object.entries(detailLabels)) {
      const term = document.createElement("dt");
      term.textContent = label;
      const value = document.createElement("dd");
      value.textContent = String(order[key] ?? "Not provided");
      definitionList.append(term, value);
    }

    details.append(detailsToggle, definitionList);
    item.append(heading, detailsSummary, details);
    historyList.append(item);
  }
}

function savePrediction(features, predictedIsLate, lateProbability) {
  const predictions = readSavedPredictions();
  predictions.unshift({
    created_at: new Date().toISOString(),
    features,
    predicted_is_late: predictedIsLate,
    late_probability: lateProbability
  });
  localStorage.setItem(
    HISTORY_STORAGE_KEY,
    JSON.stringify(predictions.slice(0, MAX_SAVED_PREDICTIONS))
  );
}

clearHistoryButton.addEventListener("click", () => {
  try {
    localStorage.removeItem(HISTORY_STORAGE_KEY);
    renderHistory();
    message.textContent = "Past predictions cleared from this browser.";
    message.className = "notice success";
  } catch {
    message.textContent = "This browser could not clear the saved history.";
    message.className = "notice error";
  }
});

renderHistory();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  message.textContent = "";
  message.className = "notice";
  button.disabled = true;
  button.textContent = "Getting prediction...";

  const values = Object.fromEntries(new FormData(form).entries());
  const features = {
    scheduled_shipping_days: Number(values.scheduled_shipping_days),
    shipping_mode: values.shipping_mode,
    category_name: values.category_name.trim(),
    department_name: values.department_name.trim(),
    quantity: Number(values.quantity),
    product_price: Number(values.product_price),
    discount_rate: values.discount_rate === "" ? 0 : Number(values.discount_rate),
    order_country: values.order_country.trim(),
    order_region: values.order_region.trim(),
    market: values.market.trim(),
    order_datetime: values.order_datetime,
    order_state: values.order_state.trim(),
    order_city: values.order_city.trim()
  };


  try {
    const response = await fetch(`${API_BASE_URL}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features })
    });
    const responseText = await response.text();
    let result;
    try {
      result = JSON.parse(responseText);
    } catch {
      const responseType =
        response.headers.get("content-type") || "unknown content type";
      const responseKind = responseText.trim() ? "non-JSON" : "empty";
      throw new Error(
        `Prediction API returned a ${responseKind} response ` +
          `(HTTP ${response.status}, ${responseType}). ` +
          "Check /api/health and the backend terminal."
      );
    }

    if (!result || typeof result !== "object" || Array.isArray(result)) {
      throw new Error(
        `Prediction API returned invalid JSON (HTTP ${response.status}).`
      );
    }

    if (!response.ok) {
      const detail =
        typeof result.detail === "string"
          ? result.detail
          : `Prediction failed (${response.status})`;
      throw new Error(detail);
    }

    const rawProbability = Number(result.late_probability);
    if (!Number.isFinite(rawProbability)) {
      throw new Error("The prediction API returned an invalid probability.");
    }
    const probability = Math.min(1, Math.max(0, rawProbability));
    const percent = (probability * 100).toFixed(1);
    const scoreRing = document.querySelector("#score-ring");
    const colorHue = 120 * (1 - probability);

    document.querySelector("#probability").textContent = `${percent}%`;
    scoreRing.style.setProperty("--score", `${probability * 100}%`);
    scoreRing.style.setProperty(
      "--score-color",
      `hsl(${colorHue} 78% 50%)`
    );

    const predictionLabel = document.querySelector("#prediction-label");
    predictionLabel.textContent = result.predicted_is_late
      ? "Likely late"
      : "Likely on time";
    predictionLabel.className = result.predicted_is_late
      ? "prediction late"
      : "prediction ontime";

    document.querySelector("#insight").textContent =
      "Prediction based on the shipment details you entered.";

    try {
      savePrediction(features, result.predicted_is_late, probability);
      renderHistory();
      message.textContent = "Prediction saved in this browser.";
      message.className = "notice success";
    } catch {
      message.textContent =
        "Prediction completed, but this browser could not save it to history.";
      message.className = "notice error";
    }
  } catch (error) {
    message.textContent = error.message.includes("Failed to fetch")
      ? "The prediction API could not be reached. Make sure the backend is running."
      : error.message;
    message.className = "notice error";
  } finally {
    button.disabled = false;
    button.textContent = "Run prediction";
  }
});
