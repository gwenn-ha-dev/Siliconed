// A picture opened by a click, Return or Space fills the screen; a click on it then shows it pixel for pixel; anywhere else,
// Esc or × closes, and the focus goes back to it. Its full-size file loads only then: a phone's page shows a smaller one.
(() => {
  const v = document.getElementById('viewer'), big = v.querySelector('img'), x = v.querySelector('button');
  let from = null;
  const close = () => {
    v.classList.remove('open', 'full'); v.hidden = true; big.removeAttribute('src'); document.body.style.overflow = '';
    if (from) from.focus({ preventScroll: true });
    from = null;
  };
  const open = img => {
    from = img; big.alt = img.alt;
    big.src = img.srcset ? img.src : img.currentSrc || img.src;
    v.hidden = false; v.classList.add('open'); document.body.style.overflow = 'hidden'; x.focus();
  };
  document.querySelectorAll('.shot img, .stage img').forEach(img => {
    img.tabIndex = 0; img.setAttribute('role', 'button');
    img.addEventListener('click', () => open(img));
    img.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(img); } });
  });
  big.addEventListener('click', e => { e.stopPropagation(); v.classList.toggle('full'); });
  v.addEventListener('click', close);
  x.addEventListener('click', e => { e.stopPropagation(); close(); });
  document.addEventListener('keydown', e => {
    if (v.hidden) return;
    if (e.key === 'Escape') close();
    if (e.key === 'Tab') { e.preventDefault(); x.focus(); }   // the viewer has one control: the focus stays on it
  });
})();
