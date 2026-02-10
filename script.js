// Optional authentication: show user info if signed in, but allow anonymous use
window.addEventListener('load', () => {
    const token = sessionStorage.getItem('userToken');
    const email = sessionStorage.getItem('userEmail');

    const headerActions = document.querySelector('.header-actions');
    const userEmailEl = document.getElementById('user-email');
    const logoutButton = document.getElementById('logout-button');

    if (token && email) {
        // User is signed in – show email and logout button
        if (headerActions) {
            headerActions.style.display = 'flex';
        }
        if (userEmailEl) {
            userEmailEl.textContent = email;
        }
        if (logoutButton) {
            logoutButton.addEventListener('click', () => {
                sessionStorage.removeItem('userToken');
                sessionStorage.removeItem('userEmail');
                // After logout, hide header actions but keep chat usable
                if (headerActions) {
                    headerActions.style.display = 'none';
                }
            });
        }
    } else {
        // Not signed in – hide header user info, keep chat open
        if (headerActions) {
            headerActions.style.display = 'none';
        }
    }
});

// Get DOM elements
const chatBox = document.getElementById('chat-box');
const userInput = document.getElementById('user-input');
const sendButton = document.getElementById('send-button');
const quickActionsContainer = document.getElementById('quick-actions');
const quickActionButtons = document.querySelectorAll('.quick-action-btn');

// Function to format timestamp
function getTimestamp() {
    const now = new Date();
    const hours = now.getHours().toString().padStart(2, '0');
    const minutes = now.getMinutes().toString().padStart(2, '0');
    return `${hours}:${minutes}`;
}

// Function to add a message to the chat box
function addMessage(message, isUser = false) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'}`;
    
    const messageContent = document.createElement('div');
    messageContent.className = 'message-content';
    messageContent.textContent = message;
    
    const messageTime = document.createElement('div');
    messageTime.className = 'message-time';
    messageTime.textContent = getTimestamp();
    
    messageDiv.appendChild(messageContent);
    messageDiv.appendChild(messageTime);
    
    chatBox.appendChild(messageDiv);
    chatBox.scrollTop = chatBox.scrollHeight; // Auto scroll to bottom
    
    // Don't hide quick actions - they'll be updated with follow-ups
}

// Function to send message to backend
async function sendToBackend(message) {
    try {
        const token = sessionStorage.getItem('userToken');
        const headers = {
            'Content-Type': 'application/json',
        };

        // Include auth header only if user is signed in
        if (token) {
            headers['Authorization'] = `Bearer ${token}`;
        }

        const response = await fetch('http://127.0.0.1:5000/chat', {
            method: 'POST',
            headers,
            body: JSON.stringify({ query: message })
        });

        const data = await response.json();
        
        // Store follow-up questions if present in response
        if (data.follow_ups && data.follow_ups.length > 0) {
            setTimeout(() => {
                showFollowUpQuestions(data.follow_ups);
            }, 500);
        }
        
        return data.answer;
    } catch (error) {
        console.error('Error:', error);
        return "I'm having trouble connecting to the server. Please make sure the backend is running.";
    }
}

// Function to show typing indicator
function showTypingIndicator() {
    const typingDiv = document.createElement('div');
    typingDiv.className = 'message bot-message typing-indicator';
    typingDiv.id = 'typing-indicator';
    
    const typingContent = document.createElement('div');
    typingContent.className = 'typing-dots';
    typingContent.innerHTML = '<span></span><span></span><span></span>';
    
    typingDiv.appendChild(typingContent);
    chatBox.appendChild(typingDiv);
    chatBox.scrollTop = chatBox.scrollHeight;
    
    return typingDiv;
}

// Function to remove typing indicator
function removeTypingIndicator() {
    const typingIndicator = document.getElementById('typing-indicator');
    if (typingIndicator) {
        typingIndicator.remove();
    }
}

// Function to handle sending messages
async function handleSendMessage(messageText = null) {
    const message = messageText || userInput.value.trim();
    if (message) {
        // Add user message to chat
        addMessage(message, true);
        
        // Clear input field
        userInput.value = '';
        
        // Disable input and button while processing
        userInput.disabled = true;
        sendButton.disabled = true;
        sendButton.classList.add('processing');
        
        // Show typing indicator
        showTypingIndicator();
        
        try {
            // Get response from backend
            const response = await sendToBackend(message);
            
            // Remove typing indicator
            removeTypingIndicator();
            
            // Add bot response
            addMessage(response);
        } catch (error) {
            removeTypingIndicator();
            addMessage("I'm having trouble processing your request. Please try again.");
        } finally {
            // Re-enable input and button
            userInput.disabled = false;
            sendButton.disabled = false;
            sendButton.classList.remove('processing');
            userInput.focus();
        }
    }
}

// Event listeners
sendButton.addEventListener('click', () => handleSendMessage());
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSendMessage();
    }
});

// Function to show follow-up questions as buttons
function showFollowUpQuestions(questions) {
    if (!quickActionsContainer) return;
    
    // Clear existing quick actions
    const existingButtons = quickActionsContainer.querySelectorAll('.quick-action-btn');
    existingButtons.forEach(btn => btn.remove());
    
    // Create new buttons for follow-up questions
    const buttonsContainer = quickActionsContainer.querySelector('.quick-actions-buttons');
    if (!buttonsContainer) return;
    
    questions.forEach(question => {
        const button = document.createElement('button');
        button.className = 'quick-action-btn';
        button.textContent = question;
        button.addEventListener('click', () => {
            handleSendMessage(question);
            button.classList.add('clicked');
            setTimeout(() => {
                button.classList.remove('clicked');
            }, 300);
        });
        buttonsContainer.appendChild(button);
    });
    
    // Show the container
    quickActionsContainer.style.display = 'flex';
}

// Add click handlers for quick action buttons
quickActionButtons.forEach(button => {
    button.addEventListener('click', () => {
        const question = button.textContent;
        handleSendMessage(question);
        
        // Add visual feedback
        button.classList.add('clicked');
        setTimeout(() => {
            button.classList.remove('clicked');
        }, 300);
    });
});

// Add initial bot greeting for all users (signed in or anonymous)
window.addEventListener('load', () => {
    // Add a small delay to ensure the header is rendered first
    setTimeout(() => {
        addMessage("Hello! I'm your mental health support chatbot. How can I help you today?");
    }, 100);
});