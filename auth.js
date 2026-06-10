// Authentication JavaScript

// Get DOM elements
const signinForm = document.getElementById('signin-form');
const signupForm = document.getElementById('signup-form');
const signinFormElement = document.getElementById('signin-form-element');
const signupStep1 = document.getElementById('signup-step1');
const signupStep2 = document.getElementById('signup-step2');
const switchToSignup = document.getElementById('switch-to-signup');
const switchToSignin = document.getElementById('switch-to-signin');
const backToStep1 = document.getElementById('back-to-step1');

// Step indicators
const step1Indicator = document.getElementById('step-1-indicator');
const step2Indicator = document.getElementById('step-2-indicator');

// API base URL
const API_BASE = 'http://127.0.0.1:5000';

// Switch between signin and signup
switchToSignup.addEventListener('click', (e) => {
    e.preventDefault();
    signinForm.classList.remove('active');
    signupForm.classList.add('active');
    resetForms();
});

switchToSignin.addEventListener('click', (e) => {
    e.preventDefault();
    signupForm.classList.remove('active');
    signinForm.classList.add('active');
    resetForms();
});

// Reset forms
function resetForms() {
    signinFormElement.reset();
    signupStep1.reset();
    signupStep2.reset();
    clearErrors();
    // Reset to step 1
    signupStep1.classList.add('active');
    signupStep2.classList.remove('active');
    step1Indicator.classList.add('active');
    step2Indicator.classList.remove('active');
}

// Clear error messages
function clearErrors() {
    document.querySelectorAll('.error-message').forEach(el => {
        el.textContent = '';
        el.style.display = 'none';
    });
}

// Show error message
function showError(elementId, message) {
    const errorEl = document.getElementById(elementId);
    errorEl.textContent = message;
    errorEl.style.display = 'block';
}

// Validate email
function isValidEmail(email) {
    return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

// Sign Up Step 1 - Validate and proceed
signupStep1.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearErrors();

    const email = document.getElementById('signup-email').value.trim();
    const password = document.getElementById('signup-password').value;
    const confirmPassword = document.getElementById('signup-confirm-password').value;

    // Validation
    if (!isValidEmail(email)) {
        showError('signup-step1-error', 'Please enter a valid email address');
        return;
    }

    if (password.length < 6) {
        showError('signup-step1-error', 'Password must be at least 6 characters long');
        return;
    }

    if (password !== confirmPassword) {
        showError('signup-step1-error', 'Passwords do not match');
        return;
    }

    // Check if email already exists
    try {
        const response = await fetch(`${API_BASE}/check-email`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ email })
        });

        const data = await response.json();
        if (data.exists) {
            showError('signup-step1-error', 'This email is already registered. Please sign in instead.');
            return;
        }

        // Store step 1 data temporarily
        sessionStorage.setItem('signup-email', email);
        sessionStorage.setItem('signup-password', password);

        // Move to step 2
        signupStep1.classList.remove('active');
        signupStep2.classList.add('active');
        step1Indicator.classList.remove('active');
        step2Indicator.classList.add('active');
    } catch (error) {
        showError('signup-step1-error', 'Unable to verify email. Please try again.');
    }
});

// Back to step 1
backToStep1.addEventListener('click', () => {
    signupStep2.classList.remove('active');
    signupStep1.classList.add('active');
    step2Indicator.classList.remove('active');
    step1Indicator.classList.add('active');
    clearErrors();
});

// Sign Up Step 2 - Complete registration
signupStep2.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearErrors();

    const name = document.getElementById('signup-name').value.trim();
    const contact = document.getElementById('signup-contact').value.trim();
    const location = document.getElementById('signup-location').value.trim();
    const emergencyContact = document.getElementById('signup-emergency-contact').value.trim();

    // Validation
    if (!name || !contact || !location || !emergencyContact) {
        showError('signup-step2-error', 'Please fill in all fields');
        return;
    }

    // Get stored email and password
    const email = sessionStorage.getItem('signup-email');
    const password = sessionStorage.getItem('signup-password');

    if (!email || !password) {
        showError('signup-step2-error', 'Session expired. Please start over.');
        resetForms();
        return;
    }

    // Submit registration
    try {
        const response = await fetch(`${API_BASE}/signup`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                email,
                password,
                name,
                contact,
                location,
                emergency_contact: emergencyContact
            })
        });

        const data = await response.json();

        if (response.ok) {
            // Store session
            sessionStorage.setItem('userToken', data.token);
            sessionStorage.setItem('userEmail', email);
            sessionStorage.removeItem('signup-email');
            sessionStorage.removeItem('signup-password');
            
            // Redirect to chat
            window.location.href = 'index.html';
        } else {
            showError('signup-step2-error', data.error || 'Registration failed. Please try again.');
        }
    } catch (error) {
        showError('signup-step2-error', 'Unable to complete registration. Please try again.');
    }
});

// Sign In
signinFormElement.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearErrors();

    const email = document.getElementById('signin-email').value.trim();
    const password = document.getElementById('signin-password').value;

    if (!isValidEmail(email)) {
        showError('signin-error', 'Please enter a valid email address');
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/signin`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ email, password })
        });

        const data = await response.json();

        if (response.ok) {
            // Store session
            sessionStorage.setItem('userToken', data.token);
            sessionStorage.setItem('userEmail', email);
            
            // Redirect to chat
            window.location.href = 'index.html';
        } else {
            showError('signin-error', data.error || 'Invalid email or password');
        }
    } catch (error) {
        showError('signin-error', 'Unable to sign in. Please try again.');
    }
});

// Check if already logged in
window.addEventListener('load', () => {
    const token = sessionStorage.getItem('userToken');
    if (token) {
        // Verify token is still valid
        fetch(`${API_BASE}/verify-session`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ token })
        })
        .then(response => response.json())
        .then(data => {
            if (data.valid) {
                window.location.href = 'index.html';
            } else {
                sessionStorage.removeItem('userToken');
                sessionStorage.removeItem('userEmail');
            }
        })
        .catch(() => {
            // If verification fails, stay on auth page
        });
    }
});
