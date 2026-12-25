/**
 * MyOwnCal Mobile API client — reuses the existing FastAPI backend.
 * Set EXPO_PUBLIC_API_BASE_URL to your LAN IP (e.g. http://192.168.1.x:8000/api/v1)
 * when testing on a physical Android device.
 */
export const API_BASE = process.env.EXPO_PUBLIC_API_BASE_URL || 'http://10.0.2.2:8000/api/v1';

export type MealType = 'breakfast' | 'lunch' | 'dinner' | 'snack';

export interface AuthResponse {
  access_token: string;
  refresh_token?: string;
  token_type: string;
}

export interface FoodItem {
  id: string;
  name: string;
  category?: string | null;
  source?: string | null;
}

export interface MealItemRecord {
  food_id: string;
  food_name?: string;
  quantity: number;
  unit: string;
  grams?: number | null;
}

export interface MealRecord {
  id: number;
  name?: string | null;
  meal_type?: MealType | null;
  created_at?: string;
  items?: MealItemRecord[];
  totals?: Record<string, number | null>;
}

export interface GateCheckResponse {
  accepted: boolean;
  status: 'food_candidate' | 'ambiguous_food' | 'no_food_detected' | 'unclear_image';
  user_message: string;
  reasons: string[];
  classifier_backend?: string;
  food_probability?: number | null;
}

export interface VoiceParseResponse {
  transcript: string;
  meal_type: string | null;
  detected_language?: string | null;
  edit_command?: { action: string; quantity?: number; unit?: string | null; target_food?: string | null } | null;
  matched_items: { food_id: string; food_name: string; quantity: number; unit: string; raw_clause?: string }[];
  unmatched_clauses: string[];
  requires_user_confirmation: boolean;
}

export interface LabelScanResponse {
  engine?: string;
  ocr_text?: string;
  basis: string;
  serving_size_g?: number | null;
  nutrients: Record<string, number | null>;
  requires_user_review: boolean;
  note: string;
}

export interface BarcodeScanResponse {
  found: boolean;
  duplicate_ignored: boolean;
  barcode?: string;
  source?: string;
  product?: {
    name?: string | null;
    brands?: string | null;
    serving_size?: string | null;
    nutrients_per_100g?: Record<string, number | null>;
  } | null;
}

export interface AnalyticsSummary {
  days?: number;
  meal_count?: number;
  totals?: Record<string, number | null>;
  daily_series?: { date: string; calories?: number | null; protein_g?: number | null; carb_g?: number | null; fat_g?: number | null }[];
}

export interface SuggestionsResponse {
  suggestions?: { title?: string; reason?: string; food_name?: string; nutrient_focus?: string }[];
  notes?: string[];
}

export function friendlyError(status: number, detail?: string): string {
  if (status === 401) return 'Please sign in again to continue.';
  if (status === 403) return 'You do not have permission for that action.';
  if (status === 404) return 'The requested item was not found.';
  if (status === 422) return detail && detail.length < 180 ? detail : 'Please check your input and try again.';
  if (status === 503) return 'This analysis feature is currently being upgraded. You can still search foods or log by voice.';
  return 'Could not connect to MyOwnCal right now. Please try again.';
}

async function callJson<T>(path: string, token: string | null, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...((init.headers as Record<string, string>) || {}) };
  if (!(init.body instanceof FormData) && init.body) {
    headers['Content-Type'] = 'application/json';
  }
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const resp = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (resp.status === 204) return undefined as T;
  const data = await resp.json().catch(() => null);
  if (!resp.ok) {
    throw new Error(friendlyError(resp.status, typeof data?.detail === 'string' ? data.detail : undefined));
  }
  return data as T;
}

export const mobileApi = {
  login: (email: string, password: string) =>
    callJson<AuthResponse>('/auth/login', null, {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    }),
  register: (email: string, password: string) =>
    callJson<AuthResponse>('/auth/register', null, {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    }),
  searchFoods: (token: string | null, query: string) =>
    callJson<FoodItem[]>(`/foods/search?q=${encodeURIComponent(query)}&limit=20`, token),
  checkFoodGate: (token: string | null, uri: string) => {
    const form = new FormData();
    form.append('image', { uri, name: 'meal.jpg', type: 'image/jpeg' } as unknown as Blob);
    return callJson<GateCheckResponse>('/recognition/reject-check', token, { method: 'POST', body: form });
  },
  previewMeal: (token: string | null, uri: string) => {
    const form = new FormData();
    form.append('image', { uri, name: 'meal.jpg', type: 'image/jpeg' } as unknown as Blob);
    return callJson<{ mode: string; gate?: GateCheckResponse; warning: string; regions?: unknown[] }>('/recognition/preview?opt_in=true', token, {
      method: 'POST',
      body: form,
    });
  },
  lookupBarcode: (token: string | null, barcode: string) =>
    callJson<BarcodeScanResponse>(`/logging/barcode/${encodeURIComponent(barcode)}`, token),
  scanLabelImage: (token: string | null, uri: string) => {
    const form = new FormData();
    form.append('image', { uri, name: 'label.jpg', type: 'image/jpeg' } as unknown as Blob);
    return callJson<LabelScanResponse>('/logging/label/scan', token, {
      method: 'POST',
      body: form,
    });
  },
  transcribeVoice: (token: string | null, uri: string, language?: string) => {
    const form = new FormData();
    form.append('audio', { uri, name: 'meal.m4a', type: 'audio/m4a' } as unknown as Blob);
    const qs = language ? `?language=${encodeURIComponent(language)}` : '';
    return callJson<VoiceParseResponse>(`/logging/voice/transcribe${qs}`, token, {
      method: 'POST',
      body: form,
    });
  },
  parseVoiceText: (token: string | null, transcript: string) =>
    callJson<VoiceParseResponse>('/logging/voice/parse', token, {
      method: 'POST',
      body: JSON.stringify({ transcript }),
    }),
  createMeal: (token: string | null, payload: { name: string; items: { food_id: string; quantity: number; unit: string }[]; meal_type?: MealType }) =>
    callJson<MealRecord>('/meals', token, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteMeal: (token: string | null, mealId: number) =>
    callJson<void>(`/meals/${mealId}`, token, { method: 'DELETE' }),
  mealExplanation: (token: string | null, mealId: number) =>
    callJson<{ summary?: string; key_contributors?: unknown[]; uncertainty_notes?: string[] }>(`/meals/${mealId}/explanation`, token),
  dailyAnalytics: (token: string | null) =>
    callJson<AnalyticsSummary>('/analytics/daily', token),
  weeklyAnalytics: (token: string | null) =>
    callJson<AnalyticsSummary>('/analytics/weekly', token),
  monthlyAnalytics: (token: string | null) =>
    callJson<AnalyticsSummary>('/analytics/monthly', token),
  suggestions: (token: string | null) =>
    callJson<SuggestionsResponse>('/analytics/suggestions', token),
  meals: (token: string | null) =>
    callJson<MealRecord[]>('/meals', token),
};
