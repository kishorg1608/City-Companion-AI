import dotenv from 'dotenv';
dotenv.config({ path: '.env.local' });
dotenv.config();
import express from 'express';
import { createServer as createViteServer } from 'vite';
import path from 'path';
import { GoogleGenAI, Type } from '@google/genai';
import helmet from 'helmet';
import cors from 'cors';
import compression from 'compression';
import rateLimit from 'express-rate-limit';
import { z } from 'zod';
import { getTranslationPrompt, getEmergencyPrompt } from './src/prompts';

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

// ─── Zod Validation Schemas ───────────────────────────────────────────────────

const TranslationSchema = z.object({
  text: z.string().min(1).max(2000),
  userLanguage: z.string().min(1).max(10).default('en'),
  direction: z.enum(['user_to_stranger', 'stranger_to_user']).default('stranger_to_user')
});

const EmergencySchema = z.object({
  incident_description: z.string().min(1).max(2000),
  timestamp: z.string(),
  location: z.object({
    latitude: z.number(),
    longitude: z.number(),
    elevation: z.number().optional()
  }).optional()
});

const TTSSchema = z.object({
  text: z.string().min(1).max(2000),
  language: z.string().optional()
});

// ─── Server Bootstrap ─────────────────────────────────────────────────────────

async function startServer() {
  const app = express();
  const PORT = 3000;

  // Security & efficiency middleware
  app.use(helmet({ contentSecurityPolicy: false }));
  app.use(cors());
  app.use(compression());
  app.use(express.json({ limit: '10kb' }));

  // Rate limiting
  const apiLimiter = rateLimit({
    windowMs: 15 * 60 * 1000,
    max: 100,
    message: { error: 'Too many requests, please try again later.' }
  });
  app.use('/api/', apiLimiter);

  // ─── Translation Endpoint ─────────────────────────────────────────────────

  app.post('/api/translate', async (req, res) => {
    try {
      const parsed = TranslationSchema.parse(req.body);
      const { text, userLanguage, direction } = parsed;

      const prompt = getTranslationPrompt(text, userLanguage, direction);

      const response = await ai.models.generateContent({
        model: 'gemini-flash-latest',
        contents: prompt,
        config: {
          temperature: 0.3, // Lower temperature to prevent hallucination looping
          maxOutputTokens: 1024,
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              mode: { type: Type.STRING },
              language_detected: { type: Type.STRING },
              translated_text: { type: Type.STRING },
              response: { type: Type.STRING },
              voice_response: { type: Type.STRING },
              helpful_tip: { type: Type.STRING }
            },
            required: ['mode', 'language_detected', 'translated_text', 'response', 'voice_response']
          }
        }
      });

      let jsonResponse;
      try {
        jsonResponse = JSON.parse(response.text || '{}');
      } catch (parseError) {
        console.error('Failed to parse Gemini Translation JSON:', response.text?.slice(0, 500) + '...');
        return res.status(500).json({ error: 'AI generated invalid data format.' });
      }
      res.json(jsonResponse);
    } catch (error: unknown) {
      if (error instanceof z.ZodError) {
        return res.status(400).json({ error: 'Invalid input data', details: error.issues });
      }
      console.error('Translation error:', error);
      res.status(500).json({ error: 'Failed to process translation' });
    }
  });

  // ─── TTS Endpoint (Gemini Native Voice) ───────────────────────────────────

  app.post('/api/tts', async (req, res) => {
    try {
      const parsed = TTSSchema.parse(req.body);
      const { text } = parsed;

      const response = await ai.models.generateContent({
        model: 'gemini-2.5-flash-preview-tts',
        contents: [{ parts: [{ text: `Say naturally and clearly: ${text}` }] }],
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: 'Kore' }
            }
          }
        }
      });

      const audioData = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (!audioData) {
        return res.status(500).json({ error: 'No audio data returned from TTS' });
      }

      res.json({ audio: audioData, sampleRate: 24000, channels: 1 });
    } catch (error: unknown) {
      if (error instanceof z.ZodError) {
        return res.status(400).json({ error: 'Invalid input data', details: error.issues });
      }
      console.error('TTS error:', error);
      res.status(500).json({ error: 'Failed to generate speech' });
    }
  });

  // ─── Emergency SOS Endpoint ───────────────────────────────────────────────

  app.post('/api/emergency-sos', async (req, res) => {
    try {
      const parsed = EmergencySchema.parse(req.body);
      const { incident_description, timestamp, location } = parsed;

      const prompt = getEmergencyPrompt(incident_description, timestamp, location);

      const response = await ai.models.generateContent({
        model: 'gemini-flash-latest',
        contents: prompt,
        config: {
          temperature: 0.1, // Near zero for emergency deterministic output
          maxOutputTokens: 8192,
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              mode: { type: Type.STRING },
              language_detected: { type: Type.STRING },
              emergency_type: { type: Type.STRING },
              urgency_level: { type: Type.STRING },
              extracted_details: {
                type: Type.OBJECT,
                properties: {
                  what_happened: { type: Type.STRING },
                  people_involved: { type: Type.STRING },
                  location: { type: Type.STRING },
                  injuries: { type: Type.STRING },
                  immediate_danger: { type: Type.STRING }
                }
              },
              sos_required: { type: Type.BOOLEAN },
              agencies_to_notify: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    agency: { type: Type.STRING },
                    priority: { type: Type.NUMBER },
                    reason: { type: Type.STRING }
                  }
                }
              },
              action_steps: {
                type: Type.ARRAY,
                items: { type: Type.STRING }
              },
              sos_message: { type: Type.STRING },
              user_response: { type: Type.STRING }
            },
            required: ['mode', 'language_detected', 'emergency_type', 'urgency_level', 'extracted_details', 'sos_required', 'agencies_to_notify', 'action_steps', 'sos_message', 'user_response']
          }
        }
      });

      let jsonResponse;
      try {
        jsonResponse = JSON.parse(response.text || '{}');
      } catch (parseError) {
        console.error('Failed to parse Gemini Emergency JSON:', response.text?.slice(0, 500) + '...');
        return res.status(500).json({ error: 'AI generated invalid data format.' });
      }
      res.json(jsonResponse);
    } catch (error: unknown) {
      if (error instanceof z.ZodError) {
        return res.status(400).json({ error: 'Invalid input data', details: error.issues });
      }
      console.error('Emergency SOS error:', error);
      res.status(500).json({ error: 'Failed to process emergency SOS' });
    }
  });

  // ─── Vite Dev Server / Static Serving ─────────────────────────────────────

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
