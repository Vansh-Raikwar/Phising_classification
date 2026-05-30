// Network Background Animation
const canvas = document.getElementById('bgCanvas');
if (canvas) {
  const ctx = canvas.getContext('2d');
  let width, height;
  let particles = [];

  function init() {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
    particles = [];
    const numParticles = Math.min(Math.floor((width * height) / 15000), 100);
    
    for (let i = 0; i < numParticles; i++) {
      particles.push({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.5,
        vy: (Math.random() - 0.5) * 0.5,
        radius: Math.random() * 1.5 + 0.5
      });
    }
  }

  function animate() {
    ctx.clearRect(0, 0, width, height);
    
    // Update & draw particles
    ctx.fillStyle = 'rgba(59, 130, 246, 0.5)';
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      p.x += p.vx;
      p.y += p.vy;
      
      if (p.x < 0 || p.x > width) p.vx *= -1;
      if (p.y < 0 || p.y > height) p.vy *= -1;
      
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
      ctx.fill();
    }
    
    // Draw connections
    ctx.lineWidth = 0.5;
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        
        if (dist < 150) {
          const alpha = 1 - (dist / 150);
          ctx.strokeStyle = `rgba(59, 130, 246, ${alpha * 0.2})`;
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.stroke();
        }
      }
    }
    
    requestAnimationFrame(animate);
  }

  window.addEventListener('resize', init);
  init();
  animate();
}

// Toast System
const toastContainer = document.createElement('div');
toastContainer.className = 'toast-container';
document.body.appendChild(toastContainer);

function showToast(message, type = 'info', duration = 4000) {
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  
  const icon = type === 'success' ? '✓' : type === 'error' ? '✗' : 'ℹ';
  toast.innerHTML = `<span style="font-weight:bold;font-size:16px">${icon}</span> <span>${message}</span>`;
  
  toastContainer.appendChild(toast);
  
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(100%)';
    toast.style.transition = 'all 0.3s ease';
    setTimeout(() => toast.remove(), 300);
  }, duration);
}

// Dropzone Utility
function setupDropzone(zoneId, inputId, chipId, btnId) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const chips = document.getElementById(chipId);
  const btn = document.getElementById(btnId);
  
  if (!zone || !input) return;

  ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
    zone.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); });
  });

  ['dragenter', 'dragover'].forEach(evt => {
    zone.addEventListener(evt, () => zone.classList.add('dragover'));
  });

  ['dragleave', 'drop'].forEach(evt => {
    zone.addEventListener(evt, () => zone.classList.remove('dragover'));
  });

  zone.addEventListener('drop', e => {
    const files = e.dataTransfer.files;
    if (files.length) {
      input.files = files;
      updateUI();
    }
  });

  input.addEventListener('change', updateUI);

  function updateUI() {
    if (input.files.length > 0) {
      const file = input.files[0];
      const size = (file.size / 1024 / 1024).toFixed(2);
      chips.innerHTML = `<div class="file-chip"><span class="file-chip-icon">📄</span> ${file.name} <span style="color:var(--text-muted)">(${size} MB)</span></div>`;
      if (btn) btn.disabled = false;
    } else {
      chips.innerHTML = '';
      if (btn) btn.disabled = true;
    }
  }
}
