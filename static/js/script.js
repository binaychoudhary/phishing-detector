// ============================================================================
// AI Phishing Email Detection - Custom JS
// ============================================================================

document.addEventListener("DOMContentLoaded", function () {
    // Simple fade-in animation trigger for cards as they enter the viewport
    const cards = document.querySelectorAll(".feature-card, .tech-badge, .card");

    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = "1";
                entry.target.style.transform = "translateY(0)";
            }
        });
    }, { threshold: 0.1 });

    cards.forEach((card) => {
        observer.observe(card);
    });

    // Disable analyze button while submitting to prevent double submission
    const detectorForm = document.querySelector("form[action*='detector']");
    if (detectorForm) {
        detectorForm.addEventListener("submit", function () {
            const btn = detectorForm.querySelector("button[type='submit']");
            if (btn) {
                btn.disabled = true;
                btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing...';
            }
        });
    }
});
