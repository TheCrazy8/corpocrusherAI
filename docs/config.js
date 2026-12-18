// Public configuration ONLY. No privileged Supabase keys or model API keys.
window.MODULAR_CONFIG = {
  supabaseUrl: "https://YOUR_PROJECT.supabase.co",
  supabaseKey: "sb_publishable_REPLACE",
  backends: {
    "Local development": "http://localhost:8000",
    // "Hosted": "https://YOUR_BACKEND_HOST",
    // "Self-hosted": "https://YOUR_SERVER"
  }
};
