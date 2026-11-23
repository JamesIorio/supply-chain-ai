const form = document.querySelector("#prediction-form");
const button = document.querySelector("#submit-button");
const message = document.querySelector("#form-message");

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
    order_country: values.order_country.trim(),
    order_region: values.order_region.trim(),
    market: values.market.trim(),
    order_datetime: values.order_datetime,
    order_state: values.order_state.trim(),
    order_city: values.order_city.trim()
  };

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features })
    });
    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.detail || `Prediction failed (${response.status})`);
    }

    const probability = Number(result.late_probability);
    const percent = (probability * 100).toFixed(1);

    document.querySelector("#probability").textContent = `${percent}%`;
    document.querySelector("#score-ring").style.setProperty(
      "--score",
      `${probability * 100}%`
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
