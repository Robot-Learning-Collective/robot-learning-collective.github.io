// Keep resources available when JavaScript is disabled or fails to load.
document.querySelectorAll('.materials-toggle').forEach((button) => {
  const resources = document.getElementById(button.getAttribute('aria-controls'));
  if (!resources) return;

  const sessionTitle = button.closest('.session-content').querySelector('h3').textContent;
  resources.hidden = true;
  button.hidden = false;

  button.addEventListener('click', () => {
    const expanded = button.getAttribute('aria-expanded') !== 'true';
    resources.hidden = !expanded;
    button.setAttribute('aria-expanded', String(expanded));
    button.setAttribute('aria-label', `${expanded ? 'Hide' : 'Show'} materials for ${sessionTitle}`);
    button.title = expanded ? 'Hide materials' : 'Show materials';
  });
});
