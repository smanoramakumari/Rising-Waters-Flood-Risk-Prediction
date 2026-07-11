/* ═══════════════════════════════════════════════════════════════════════
   Rising Waters — Client-Side JavaScript
   ═══════════════════════════════════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', () => {
    initFormValidation();
    initAnimations();
    initNavHighlight();
    initConfidenceBar();
});

/* ── Form Validation ──────────────────────────────────────────────────── */
function initFormValidation() {
    const form = document.getElementById('prediction-form');
    if (!form) return;

    const inputs = form.querySelectorAll('input[type="number"]');

    inputs.forEach(input => {
        // Live value display
        input.addEventListener('input', () => {
            const hint = input.parentElement.querySelector('.input-hint');
            if (hint && input.value) {
                const min = parseFloat(input.min);
                const max = parseFloat(input.max);
                const val = parseFloat(input.value);

                if (val < min || val > max) {
                    input.style.borderColor = '#ef4444';
                    hint.style.color = '#ef4444';
                    hint.textContent = `Value must be between ${min} and ${max}`;
                } else {
                    input.style.borderColor = '';
                    hint.style.color = '';
                    hint.textContent = `Range: ${min} – ${max}`;
                }
            }
        });

        // Subtle focus animation
        input.addEventListener('focus', () => {
            input.parentElement.classList.add('focused');
        });

        input.addEventListener('blur', () => {
            input.parentElement.classList.remove('focused');
        });
    });

    // Form submission with loading state
    form.addEventListener('submit', (e) => {
        const submitBtn = form.querySelector('.btn-primary');
        const spinner = form.querySelector('.spinner');
        let valid = true;

        inputs.forEach(input => {
            const min = parseFloat(input.min);
            const max = parseFloat(input.max);
            const val = parseFloat(input.value);

            if (isNaN(val) || val < min || val > max) {
                input.style.borderColor = '#ef4444';
                input.focus();
                valid = false;
            }
        });

        if (!valid) {
            e.preventDefault();
            return;
        }

        if (submitBtn) {
            submitBtn.textContent = 'Analyzing...';
            submitBtn.style.opacity = '0.7';
            submitBtn.style.pointerEvents = 'none';
        }
        if (spinner) spinner.style.display = 'inline-block';
    });
}

/* ── Scroll Animations ────────────────────────────────────────────────── */
function initAnimations() {
    const observer = new IntersectionObserver(
        (entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('animate-in');
                    observer.unobserve(entry.target);
                }
            });
        },
        { threshold: 0.1, rootMargin: '0px 0px -50px 0px' }
    );

    document.querySelectorAll('.card, .stat-card, .feature-card, .about-card').forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(20px)';
        el.style.transition = 'opacity 0.6s ease-out, transform 0.6s ease-out';
        observer.observe(el);
    });
}

/* Watch for the class addition */
const style = document.createElement('style');
style.textContent = `
    .animate-in {
        opacity: 1 !important;
        transform: translateY(0) !important;
    }
`;
document.head.appendChild(style);

/* ── Navigation Highlight ─────────────────────────────────────────────── */
function initNavHighlight() {
    const currentPath = window.location.pathname;
    const navLinks = document.querySelectorAll('.nav-links a');

    navLinks.forEach(link => {
        const href = link.getAttribute('href');
        if (href === currentPath || (currentPath === '/' && href === '/')) {
            link.classList.add('active');
        }
    });
}

/* ── Confidence Bar Animation ─────────────────────────────────────────── */
function initConfidenceBar() {
    const fill = document.querySelector('.confidence-fill');
    if (!fill) return;

    const targetWidth = fill.getAttribute('data-width');
    if (targetWidth) {
        // Start at 0, animate to target
        fill.style.width = '0%';
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                fill.style.width = targetWidth + '%';
            });
        });
    }
}

/* ── Ripple Effect ────────────────────────────────────────────────────── */
document.addEventListener('click', (e) => {
    const btn = e.target.closest('.btn');
    if (!btn) return;

    const ripple = document.createElement('span');
    const rect = btn.getBoundingClientRect();
    const size = Math.max(rect.width, rect.height);

    ripple.style.cssText = `
        position: absolute;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.2);
        width: ${size}px;
        height: ${size}px;
        left: ${e.clientX - rect.left - size / 2}px;
        top: ${e.clientY - rect.top - size / 2}px;
        transform: scale(0);
        animation: rippleAnim 0.6s ease-out;
        pointer-events: none;
    `;

    btn.style.position = 'relative';
    btn.style.overflow = 'hidden';
    btn.appendChild(ripple);

    setTimeout(() => ripple.remove(), 600);
});

const rippleStyle = document.createElement('style');
rippleStyle.textContent = `
    @keyframes rippleAnim {
        to { transform: scale(2.5); opacity: 0; }
    }
`;
document.head.appendChild(rippleStyle);
