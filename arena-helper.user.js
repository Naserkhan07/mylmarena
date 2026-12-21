// ==UserScript==
// @name         Arena Rust Bridge Token Feeder
// @namespace    https://arena.ai/
// @version      1.0
// @description  Feeds fresh reCAPTCHA v2 tokens, cx, cookies, and model list to Render bridge
// @match        https://arena.ai/*
// @grant        GM_xmlhttpRequest
// ==/UserScript==

(function () {
    'use strict';
    const BRIDGE_URL = "https://YOUR-RENDER-URL.onrender.com";
    const API_KEY = "sk-naveed-arena-2026";

    // Intercept outgoing create-evaluation requests to harvest fresh cx & recaptchaV2Token & models
    const origFetch = window.fetch;
    window.fetch = async function (...args) {
        try {
            const url = typeof args[0] === "string" ? args[0] : (args[0] && args[0].url) || "";
            if (url.includes("/nextjs-api/stream/create-evaluation") && args[1] && args[1].body) {
                const parsed = JSON.parse(args[1].body);
                if (parsed.recaptchaV2Token && parsed.cx) {
                    pushToBridge({
                        recaptchaV2Token: parsed.recaptchaV2Token,
                        cx: parsed.cx,
                        cookie: document.cookie
                    });
                }
            }
        } catch (_) {}
        return origFetch.apply(this, args);
    };

    function pushToBridge(payload) {
        GM_xmlhttpRequest({
            method: "POST",
            url: `${BRIDGE_URL}/v1/arena/session`,
            headers: {
                "Content-Type": "application/json",
                "Authorization": `Bearer ${API_KEY}`
            },
            data: JSON.stringify(payload)
        });
    }

    // Periodically sync cookies & check if Render has a pending request waiting for a token
    setInterval(() => {
        GM_xmlhttpRequest({
            method: "GET",
            url: `${BRIDGE_URL}/v1/arena/pending`,
            headers: { "Authorization": `Bearer ${API_KEY}` },
            onload: (res) => {
                try {
                    const info = JSON.parse(res.responseText);
                    if (info.need_token && window.grecaptcha && window.grecaptcha.execute) {
                        window.grecaptcha.execute().then((token) => {
                            if (token) {
                                pushToBridge({
                                    recaptchaV2Token: token,
                                    cx: crypto.randomUUID().replace(/-/g, "").slice(0, 20),
                                    cookie: document.cookie
                                });
                            }
                        }).catch(() => {});
                    }
                } catch (_) {}
            }
        });
    }, 4000);
})();
