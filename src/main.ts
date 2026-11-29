import { WintermarktApp } from './App';

function renderFatalError(container: HTMLElement, error: unknown): void {
  const details =
    error instanceof Error
      ? `${error.name}: ${error.message}${error.stack ? `\n\n${error.stack}` : ''}`
      : String(error);

  container.innerHTML = '';

  const backdrop = document.createElement('div');
  backdrop.className = 'fatal-error-backdrop wm-fatal-error';
  backdrop.setAttribute('role', 'alertdialog');
  backdrop.setAttribute('aria-modal', 'true');
  backdrop.setAttribute('aria-label', 'Wintermarkt 1898 Initialization Error');

  const card = document.createElement('div');
  card.className = 'fatal-error-card wm-fatal-error-card';

  const badge = document.createElement('div');
  badge.className = 'fatal-error-badge';
  badge.textContent = 'Renderer Initialization Failed';

  const title = document.createElement('h1');
  title.className = 'fatal-error-title';
  title.textContent = 'Unable to Start Wintermarkt 1898';

  const message = document.createElement('p');
  message.className = 'fatal-error-message';
  message.textContent =
    'A WebGPU or WebGL 2 graphics context could not be initialized on this browser session. You can reload the page or try the lightweight procedural mode.';

  const pre = document.createElement('pre');
  pre.className = 'fatal-error-details';
  pre.textContent = details;

  const actions = document.createElement('div');
  actions.className = 'fatal-error-actions';

  const proceduralBtn = document.createElement('button');
  proceduralBtn.type = 'button';
  proceduralBtn.className = 'fatal-error-button';
  proceduralBtn.textContent = 'Try Procedural Mode';
  proceduralBtn.addEventListener('click', () => {
    const url = new URL(window.location.href);
    url.searchParams.set('procedural', '1');
    window.location.href = url.toString();
  });

  const reloadBtn = document.createElement('button');
  reloadBtn.type = 'button';
  reloadBtn.className = 'fatal-error-button';
  reloadBtn.textContent = 'Reload Experience';
  reloadBtn.addEventListener('click', () => {
    window.location.reload();
  });

  actions.append(proceduralBtn, reloadBtn);
  card.append(badge, title, message, pre, actions);
  backdrop.appendChild(card);
  container.appendChild(backdrop);
}

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById('market-canvas');
  const hudRoot = document.getElementById('hud-root') ?? document.body;

  if (!(canvas instanceof HTMLCanvasElement)) {
    renderFatalError(
      hudRoot,
      new Error('Missing required <canvas id="market-canvas"> mount element.'),
    );
    return;
  }

  let app: WintermarktApp | null = null;
  let cleanedUp = false;

  const cleanup = (): void => {
    if (cleanedUp) return;
    cleanedUp = true;
    app?.dispose();
    app = null;
  };

  window.addEventListener('beforeunload', cleanup);

  try {
    app = new WintermarktApp(canvas, hudRoot);
    await app.init();
  } catch (error) {
    cleanup();
    window.removeEventListener('beforeunload', cleanup);
    console.error('[Wintermarkt 1898] Fatal initialization error:', error);
    renderFatalError(hudRoot, error);
  }
}

void bootstrap();
