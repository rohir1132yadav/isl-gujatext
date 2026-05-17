import React, { useEffect } from 'react';
import legacyMarkup from './legacy.html?raw';
import legacyScript from './legacy.js?raw';
import './legacy.css';

function App() {
  useEffect(() => {
    const script = document.createElement('script');
    script.id = 'isl-gujatext-legacy-runtime';
    script.textContent = legacyScript;
    document.body.appendChild(script);

    return () => {
      try {
        window.stopCam?.();
        window.stopLearn?.();
      } catch {
        // Best-effort cleanup for development hot reloads.
      }
      script.remove();
    };
  }, []);

  return <div dangerouslySetInnerHTML={{ __html: legacyMarkup }} />;
}

export default App;
