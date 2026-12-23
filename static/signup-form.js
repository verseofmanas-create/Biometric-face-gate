document.querySelectorAll("[data-student-signup-form]").forEach((form) => {
  const passwordInput = form.querySelector("[data-password-input]");
  const strengthFill = form.querySelector("[data-password-strength-fill]");
  const strengthLabel = form.querySelector("[data-password-strength-label]");
  const suggestButton = form.querySelector("[data-password-suggest]");
  const branchSelect = form.querySelector("[data-branch-select]");
  const otherBranch = form.querySelector("[data-other-branch]");

  if (passwordInput && strengthFill && strengthLabel) {
    passwordInput.addEventListener("input", () => {
      const password = passwordInput.value;
      const checks = [
        password.length >= 8,
        /[A-Z]/.test(password),
        /[a-z]/.test(password),
        /\d/.test(password),
        /[^A-Za-z0-9]/.test(password),
      ];
      const score = checks.filter(Boolean).length;
      strengthFill.style.width = `${score * 20}%`;
      strengthFill.className = `strength-fill ${score <= 2 ? "weak" : score <= 4 ? "medium" : "strong"}`;
      strengthLabel.textContent = score === 5
        ? "Strong password"
        : `Password strength: ${["very weak", "weak", "weak", "fair", "good"][score]}`;
    });
  }

  if (suggestButton && passwordInput) {
    suggestButton.addEventListener("click", () => {
      if (!window.crypto || !window.crypto.getRandomValues) {
        if (strengthLabel) {
          strengthLabel.textContent = "Secure password suggestions require HTTPS or localhost.";
        }
        return;
      }

      const sets = [
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "abcdefghijklmnopqrstuvwxyz",
        "0123456789",
        "!@#$%^&*()-_=+",
      ];
      const alphabet = sets.join("");
      const randomIndex = (limit) => {
        const range = 0x100000000;
        const cutoff = Math.floor(range / limit) * limit;
        const value = new Uint32Array(1);
        do {
          window.crypto.getRandomValues(value);
        } while (value[0] >= cutoff);
        return value[0] % limit;
      };
      const characters = sets.map((set) => set[randomIndex(set.length)]);
      for (let index = characters.length; index < 18; index += 1) {
        characters.push(alphabet[randomIndex(alphabet.length)]);
      }
      for (let index = characters.length - 1; index > 0; index -= 1) {
        const swapIndex = randomIndex(index + 1);
        [characters[index], characters[swapIndex]] = [characters[swapIndex], characters[index]];
      }
      passwordInput.value = characters.join("");
      passwordInput.dispatchEvent(new Event("input", { bubbles: true }));
      passwordInput.focus();
    });
  }

  if (branchSelect && otherBranch) {
    const updateOtherBranch = () => {
      const isOther = branchSelect.value === "Other";
      otherBranch.hidden = !isOther;
      otherBranch.required = isOther;
      if (!isOther) otherBranch.value = "";
    };
    branchSelect.addEventListener("change", updateOtherBranch);
    updateOtherBranch();
  }
});
