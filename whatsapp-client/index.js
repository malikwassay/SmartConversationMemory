'use strict';

require('dotenv').config();
const { Client, LocalAuth } = require('whatsapp-web.js');
const qrcode = require('qrcode-terminal');
const axios  = require('axios');

const AI_BACKEND_URL     = process.env.AI_BACKEND_URL     || 'http://localhost:8000';
const ALLOW_GROUPS       = process.env.ALLOW_GROUP_MESSAGES === 'true';
const REQUEST_TIMEOUT_MS = parseInt(process.env.REQUEST_TIMEOUT_MS || '30000', 10);
const MAX_RETRIES        = 3;

// ------------------------------------------------------------------ //
//  WhatsApp client initialisation
// ------------------------------------------------------------------ //

const client = new Client({
    authStrategy: new LocalAuth({ clientId: 'ai-assistant' }),
    puppeteer: {
        headless: true,
        args: [
            '--no-sandbox',
            '--disable-setuid-sandbox',
            '--disable-dev-shm-usage',
            '--disable-accelerated-2d-canvas',
            '--no-first-run',
            '--no-zygote',
            '--single-process',
            '--disable-gpu',
        ],
    },
});

// ------------------------------------------------------------------ //
//  Event handlers
// ------------------------------------------------------------------ //

client.on('qr', (qr) => {
    console.log('\n📱  Scan this QR code in WhatsApp → Linked Devices → Link a Device:\n');
    qrcode.generate(qr, { small: true });
    console.log('\nWaiting for scan…\n');
});

client.on('ready', () => {
    console.log('✅  WhatsApp client is ready!');
    console.log('🤖  AI assistant is active and listening for messages.\n');
});

client.on('auth_failure', (msg) => {
    console.error('❌  Authentication failed:', msg);
    process.exit(1);
});

client.on('disconnected', (reason) => {
    console.warn('⚠️   WhatsApp disconnected:', reason);
    console.log('↺   Reinitialising in 5 s…');
    setTimeout(() => client.initialize(), 5000);
});

// ------------------------------------------------------------------ //
//  Message handler
// ------------------------------------------------------------------ //

client.on('message', async (msg) => {
    // Filter non-text and unwanted message types
    if (msg.type !== 'chat')                          return;
    if (msg.isGroupMsg && !ALLOW_GROUPS)              return;
    if (msg.fromMe)                                   return;
    if (!msg.body || !msg.body.trim())                return;

    const userId  = msg.from;  // e.g. 923001234567@c.us
    const text    = msg.body.trim();

    console.log(`\n📩  [${new Date().toLocaleTimeString()}] ${userId}: ${text}`);

    try {
        // Show typing indicator
        const chat = await msg.getChat();
        await chat.sendStateTyping();

        const result = await callBackendWithRetry(userId, text);

        // Stop typing indicator
        await chat.clearState();

        if (result?.reply) {
            await msg.reply(result.reply);

            console.log(`✅  Reply sent  |  intent: ${result.intent}  |  gap: ${result.session_gap_hours}h`);
            if (result.had_incomplete_booking) {
                console.log('    ↩️  Resumed incomplete booking context');
            }
        } else {
            await msg.reply("I'm sorry, I couldn't process your message right now. Please try again.");
        }
    } catch (err) {
        console.error(`❌  Failed to handle message from ${userId}:`, err.message);
        try {
            await msg.reply(
                "I apologise — I'm experiencing a technical issue. Please try again in a moment."
            );
        } catch (_) { /* ignore reply errors */ }
    }
});

// ------------------------------------------------------------------ //
//  Backend call with exponential back-off retry
// ------------------------------------------------------------------ //

async function callBackendWithRetry(userId, message) {
    for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
        try {
            const { data } = await axios.post(
                `${AI_BACKEND_URL}/process-message`,
                { user_id: userId, message },
                { timeout: REQUEST_TIMEOUT_MS, headers: { 'Content-Type': 'application/json' } }
            );
            return data;
        } catch (err) {
            const isLast = attempt === MAX_RETRIES;
            console.warn(`⚠️   Backend attempt ${attempt}/${MAX_RETRIES} failed: ${err.message}`);
            if (isLast) throw err;
            await sleep(1000 * attempt); // 1 s, 2 s, …
        }
    }
}

// ------------------------------------------------------------------ //
//  Backend health check on startup
// ------------------------------------------------------------------ //

async function checkBackendHealth() {
    try {
        const { data } = await axios.get(`${AI_BACKEND_URL}/health`, { timeout: 5000 });
        console.log(`✅  AI backend healthy: ${JSON.stringify(data)}`);
        return true;
    } catch {
        console.error(`❌  AI backend not reachable at ${AI_BACKEND_URL}`);
        console.error('    Make sure the Python backend is running: cd ai-backend && python main.py');
        return false;
    }
}

// ------------------------------------------------------------------ //
//  Graceful shutdown
// ------------------------------------------------------------------ //

async function shutdown(signal) {
    console.log(`\n⏹️   Received ${signal}. Shutting down gracefully…`);
    try { await client.destroy(); } catch (_) {}
    process.exit(0);
}

process.on('SIGINT',  () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));

// ------------------------------------------------------------------ //
//  Boot
// ------------------------------------------------------------------ //

function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

(async () => {
    console.log('🚀  Starting AI WhatsApp Assistant…\n');
    await checkBackendHealth();
    console.log('\n🔄  Initialising WhatsApp client…');
    await client.initialize();
})().catch((err) => {
    console.error('Fatal startup error:', err);
    process.exit(1);
});
