export type Nutrients = { energy_kcal: number | null; protein_g: number | null; carbohydrate_g: number | null; fat_g: number | null; fiber_g: number | null; calcium_mg?: number | null; iron_mg?: number | null; sodium_mg?: number | null; potassium_mg?: number | null; magnesium_mg?: number | null; zinc_mg?: number | null; vitamin_c_mg?: number | null; thiamin_mg?: number | null; riboflavin_mg?: number | null; niacin_mg?: number | null; vitamin_b6_mg?: number | null };
export type Serving = { unit: string; grams: number };
export type Food = { id: string | number; name: string; category?: string; servings?: Serving[] };
export type MealItem = { food_id: string | number; quantity: number; unit: string; servings?: Serving[]; name?: string; estimated_grams?: number; nutrients?: Nutrients };
export type Meal = { id: string | number; items: MealItem[]; preparation?: string; name?: string; created_at?: string; eaten_at?: string; totals?: Nutrients; nutrients?: Nutrients };
export type Period = { date: string; totals: Nutrients };
export type Analytics = { periods: Period[]; totals: Nutrients };
export type Goals = Partial<{ energy_kcal: number; protein_g: number; carbohydrate_g: number; fat_g: number; fiber_g: number }>;
export type Recognition = { status: 'ready' | 'unavailable'; model_version?: string; items: MealItem[]; message?: string };
export type Calculation = { items: MealItem[]; totals: Nutrients; uncertainty_note?: string };
export type Explanation = { highlights: { nutrient: string; total: number; unit: string; top_food?: string | null; note: string }[]; missing_nutrients: string[]; uncertainty: string; medical_notice: string };
export type Suggestions = { status: string; logged_days: number; suggestions: { nutrient: string; message: string }[]; note: string };
export const zero: Nutrients = { energy_kcal: 0, protein_g: 0, carbohydrate_g: 0, fat_g: 0, fiber_g: 0 };
const base = (import.meta.env.VITE_API_BASE_URL || '/api/v1').replace(/\/$/, '');
const tokenKey = 'myowncal_access_token';
export const auth = { get: () => localStorage.getItem(tokenKey), set: (token: string) => { localStorage.setItem(tokenKey, token); window.dispatchEvent(new Event('auth-change')); }, clear: () => { localStorage.removeItem(tokenKey); window.dispatchEvent(new Event('auth-change')); } };
function errorMessage(value: unknown): string {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.map(errorMessage).join(', ');
  if (value && typeof value === 'object' && 'msg' in value) return String(value.msg);
  return 'Something went wrong. Please try again.';
}
async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (!(init.body instanceof FormData) && init.body !== undefined) headers.set('Content-Type', 'application/json');
  const token = auth.get();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  let response: Response;
  try { response = await fetch(`${base}${path}`, { ...init, headers }); }
  catch { throw new Error('Unable to connect to the server. Check your connection and try again.'); }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 401 && !path.startsWith('/auth/')) auth.clear();
    throw new Error(errorMessage(data?.detail ?? data?.message ?? `Request failed (${response.status})`));
  }
  return data as T;
}
const json = (value: unknown) => JSON.stringify(value);
export const api = {
  register: (email: string, password: string) => request<{ access_token: string }>('/auth/register', { method: 'POST', body: json({ email, password }) }),
  login: (email: string, password: string) => request<{ access_token: string }>('/auth/login', { method: 'POST', body: json({ email, password }) }),
  searchFoods: async (q: string) => { const data = await request<Food[] | { items?: Food[]; foods?: Food[] }>('/foods/search?q=' + encodeURIComponent(q)); return Array.isArray(data) ? data : data.items ?? data.foods ?? []; },
  analyze: (image: File, preparation: string) => { const form = new FormData(); form.append('image', image); form.append('preparation', preparation); return request<Recognition>('/recognition/analyze', { method: 'POST', body: form }); },
  calculate: (items: MealItem[], preparation: string) => request<Calculation>('/nutrition/calculate', { method: 'POST', body: json({ items: items.map(({ food_id, quantity, unit }) => ({ food_id, quantity, unit })), preparation }) }),
  explain: (items: MealItem[], preparation: string) => request<Explanation>('/nutrition/explain', { method: 'POST', body: json({ items: items.map(({ food_id, quantity, unit }) => ({ food_id, quantity, unit })), preparation }) }),
  suggestions: () => request<Suggestions>('/analytics/suggestions'),
  saveMeal: (items: MealItem[], preparation: string, name?: string) => request<Meal>('/meals', { method: 'POST', body: json({ items: items.map(({ food_id, quantity, unit }) => ({ food_id, quantity, unit })), preparation, ...(name ? { name } : {}) }) }),
  updateMeal: (id: string | number, items: MealItem[], preparation: string) => request<Meal>(`/meals/${encodeURIComponent(String(id))}`, { method: 'PATCH', body: json({ items: items.map(({ food_id, quantity, unit }) => ({ food_id, quantity, unit })), preparation }) }),
  deleteMeal: (id: string | number) => request<void>(`/meals/${encodeURIComponent(String(id))}`, { method: 'DELETE' }),
  meals: async () => { const data = await request<Meal[] | { items?: Meal[]; meals?: Meal[] }>('/meals'); return Array.isArray(data) ? data : data.items ?? data.meals ?? []; },
  analytics: (range: 'daily' | 'weekly' | 'monthly') => request<Analytics>(`/analytics/${range}`),
  goals: () => request<Goals>('/analytics/goals'),
  updateGoals: (goals: Goals) => request<Goals>('/analytics/goals', { method: 'PUT', body: json(goals) }),
  preferences: () => request<unknown[]>('/preferences'),
  profile: () => request<Record<string, unknown>>('/profile'),
  updateProfile: (profile: Record<string, unknown>) => request<Record<string, unknown>>('/profile', { method: 'PUT', body: json(profile) }),
  parseVoice: (transcript: string) => request<{ transcript: string; matched_items: { food_id: string; food_name: string; quantity: number; unit: string }[]; unmatched_clauses: string[]; requires_user_confirmation: boolean }>('/logging/voice/parse', { method: 'POST', body: json({ transcript }) }),
  parseLabel: (ocr_text: string) => request<{ basis: string; serving_size_g: number | null; nutrients: Record<string, number | null>; requires_user_review: boolean; note: string }>('/logging/label/parse', { method: 'POST', body: json({ ocr_text }) }),
  lookupBarcode: (barcode: string) => request<{ found: boolean; barcode: string; source: string; product: { name?: string; brands?: string; serving_size?: string; nutrients_per_100g?: Record<string, number | null> } | null }>(`/logging/barcode/${encodeURIComponent(barcode)}`),
  previewRecognition: (image: File) => { const form = new FormData(); form.append('image', image); return request<{ mode: string; production_approved: boolean; requires_user_confirmation: boolean; nutrients_unknown: boolean; segmentation: { region_count: number; regions: { region_id: number; bbox_norm: number[]; area_fraction: number }[] }; warning: string }>('/recognition/preview?opt_in=true', { method: 'POST', body: form }); },
};
export const fmt = (n: number | null | undefined, digits = 0) => n == null || !Number.isFinite(n) ? '—' : new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(n);
export const dateLabel = (date: string | undefined, options?: Intl.DateTimeFormatOptions) => {
  if (!date) return 'Date unavailable';
  const d = new Date(/^\d{4}-\d{2}-\d{2}$/.test(date) ? `${date}T00:00:00` : date);
  return Number.isNaN(d.getTime()) ? date : new Intl.DateTimeFormat(undefined, options ?? { month: 'short', day: 'numeric', year: 'numeric' }).format(d);
};
export const periodLabel = (date: string, range: 'daily' | 'weekly' | 'monthly', compact = false) => {
  if (range === 'weekly') {
    const match = /^(\d{4})-W(\d{2})$/.exec(date);
    return match ? compact ? `W${match[2]}` : `Week ${Number(match[2])}, ${match[1]}` : dateLabel(date);
  }
  if (range === 'monthly') {
    const match = /^(\d{4})-(\d{2})$/.exec(date);
    if (match && Number(match[2]) >= 1 && Number(match[2]) <= 12) {
      const month = new Date(Number(match[1]), Number(match[2]) - 1, 1);
      return new Intl.DateTimeFormat(undefined, { month: 'short', ...(compact ? {} : { year: 'numeric' }) }).format(month);
    }
  }
  return dateLabel(date, compact ? { month: 'short', day: 'numeric' } : undefined);
};
