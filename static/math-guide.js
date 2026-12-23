(() => {
  const slider = document.getElementById("vector-angle");
  const angleValue = document.getElementById("vector-angle-value");
  const readout = document.getElementById("vector-readout");
  const vectorLine = document.getElementById("vector-v");
  const transformedLine = document.getElementById("vector-av");

  if (!slider || !angleValue || !readout || !vectorLine || !transformedLine) return;

  const updateVector = () => {
    const angle = Number(slider.value) * Math.PI / 180;
    const x = Math.cos(angle);
    const y = Math.sin(angle);
    const transformedX = 2 * x + y;
    const transformedY = x + 2 * y;
    const transformedAngle = Math.atan2(transformedY, transformedX);
    let difference = Math.abs((transformedAngle - angle) * 180 / Math.PI);
    if (difference > 90) difference = 180 - difference;

    vectorLine.setAttribute("x2", String(120 + x * 70));
    vectorLine.setAttribute("y2", String(120 - y * 70));
    transformedLine.setAttribute("x2", String(120 + transformedX * 34));
    transformedLine.setAttribute("y2", String(120 - transformedY * 34));
    angleValue.value = `${slider.value}°`;
    angleValue.textContent = `${slider.value}°`;
    readout.textContent = difference < 0.5
      ? "Av lies on the same line as v: this is an eigenvector direction."
      : `Av points ${Math.round(difference)}° away from v, so this is not an eigenvector.`;
  };

  slider.addEventListener("input", updateVector);
  updateVector();
})();

document.querySelectorAll("[data-math-target]").forEach((button) => {
  const target = document.getElementById(button.dataset.mathTarget);
  if (!target) {
    throw new Error(`Math lesson target not found: ${button.dataset.mathTarget}`);
  }

  button.addEventListener("click", () => {
    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    target.scrollIntoView({
      behavior: prefersReducedMotion ? "auto" : "smooth",
      block: "start",
    });
    target.focus({ preventScroll: true });
  });
});
