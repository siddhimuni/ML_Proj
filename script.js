function showTab(event, tabId) {
    // Prevent default anchor behavior
    if (event) {
        event.preventDefault();
    }
    
    // Hide all tab contents
    const tabContents = document.getElementsByClassName('tab-content');
    for (let i = 0; i < tabContents.length; i++) {
        tabContents[i].classList.remove('active');
    }
    
    // Remove active class from all tab links
    const tabLinks = document.getElementsByClassName('tab-link');
    for (let i = 0; i < tabLinks.length; i++) {
        tabLinks[i].classList.remove('active');
    }
    
    // Show the selected tab
    document.getElementById(tabId).classList.add('active');
    
    // Add active class to clicked tab link
    if (event) {
        event.target.classList.add('active');
    }
    
    // Close mobile menu after selecting a tab
    if (window.innerWidth <= 768) {
        const navTabs = document.getElementById('navTabs');
        const hamburger = document.querySelector('.hamburger');
        if (navTabs && hamburger) {
            navTabs.classList.remove('active');
            hamburger.classList.remove('active');
        }
    }
    
    // Scroll to top smoothly
    window.scrollTo({
        top: 0,
        behavior: 'smooth'
    });
}

// Toggle mobile menu
function toggleMenu() {
    const navTabs = document.getElementById('navTabs');
    const hamburger = document.querySelector('.hamburger');
    
    if (navTabs && hamburger) {
        navTabs.classList.toggle('active');
        hamburger.classList.toggle('active');
    }
}

// Close menu when clicking outside
document.addEventListener('click', function(event) {
    const navbar = document.querySelector('.navbar');
    const navTabs = document.getElementById('navTabs');
    const hamburger = document.querySelector('.hamburger');
    
    // Only on mobile
    if (window.innerWidth <= 768 && navTabs && hamburger) {
        // If click is outside navbar and menu is open
        if (!navbar.contains(event.target) && navTabs.classList.contains('active')) {
            navTabs.classList.remove('active');
            hamburger.classList.remove('active');
        }
    }
});

// Handle initial page load with hash
window.addEventListener('DOMContentLoaded', function() {
    // Check if there's a hash in the URL
    const hash = window.location.hash.substring(1);
    
    if (hash) {
        // Find and activate the corresponding tab
        const targetTab = document.getElementById(hash);
        const targetLink = document.querySelector(`a[href="#${hash}"]`);
        
        if (targetTab && targetLink) {
            // Hide all tabs
            const allTabs = document.getElementsByClassName('tab-content');
            for (let tab of allTabs) {
                tab.classList.remove('active');
            }
            
            // Remove active from all links
            const allLinks = document.getElementsByClassName('tab-link');
            for (let link of allLinks) {
                link.classList.remove('active');
            }
            
            // Activate selected tab
            targetTab.classList.add('active');
            targetLink.classList.add('active');
        }
    }
});

// Smooth scroll for anchor links
document.addEventListener('DOMContentLoaded', function() {
    const links = document.querySelectorAll('a[href^="#"]');
    
    links.forEach(link => {
        link.addEventListener('click', function(e) {
            const href = this.getAttribute('href');
            if (href.length > 1) {
                window.scrollTo({
                    top: 0,
                    behavior: 'smooth'
                });
            }
        });
    });
});