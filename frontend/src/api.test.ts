import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, auth, fmt, periodLabel } from './api';
import { applyTheme, getThemePreference } from './theme';

const store = new Map<string, string>();
beforeEach(() => {
  store.clear();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => store.set(key, value),
    removeItem: (key: string) => store.delete(key),
  });
  vi.stubGlobal('window', { dispatchEvent: vi.fn() });
});

describe('appearance and analytics period labels', () => {
  it('distinguishes missing nutrients from a measured zero', () => {
    expect(fmt(null)).toBe('—');
    expect(fmt(undefined)).toBe('—');
    expect(fmt(0)).toBe('0');
  });
  it('defaults to the system and honors an explicit light or dark choice', () => {
    vi.stubGlobal('window', { matchMedia: () => ({ matches: true }) });
    vi.stubGlobal('document', { documentElement: { dataset: {} } });
    expect(getThemePreference()).toBe('system');
    applyTheme(getThemePreference());
    expect(document.documentElement.dataset.theme).toBe('dark');
    store.set('myowncal_theme', 'light');
    applyTheme(getThemePreference());
    expect(document.documentElement.dataset.theme).toBe('light');
    store.set('myowncal_theme', 'invalid');
    expect(getThemePreference()).toBe('system');
  });
  it('formats ISO week and month keys without interpreting them as calendar days', () => {
    expect(periodLabel('2026-W53', 'weekly')).toBe('Week 53, 2026');
    expect(periodLabel('2026-W53', 'weekly', true)).toBe('W53');
    expect(periodLabel('2026-12', 'monthly')).toMatch(/Dec.*2026/);
    expect(periodLabel('2026-12', 'monthly', true)).toBe('Dec');
  });
});

describe('backend client', () => {
  it('sends login credentials as JSON to the real API path', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({ access_token: 'token' }), { status: 200 }));
    vi.stubGlobal('fetch', fetcher);
    expect(await api.login('a@example.com', 'password123')).toEqual({ access_token: 'token' });
    const [url, init] = fetcher.mock.calls[0];
    expect(url).toBe('/api/v1/auth/login');
    expect(JSON.parse(init.body)).toEqual({ email: 'a@example.com', password: 'password123' });
  });
  it('sends bearer authentication and only backend-supported nutrition fields', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({ items: [], totals: {} }), { status: 200 }));
    vi.stubGlobal('fetch', fetcher);
    auth.set('secret');
    await api.calculate([{ food_id: 'food_032', name: 'Boiled egg', quantity: 2, unit: 'large egg' }], 'homemade');
    const [url, init] = fetcher.mock.calls[0];
    expect(url).toBe('/api/v1/nutrition/calculate');
    expect(new Headers(init.headers).get('Authorization')).toBe('Bearer secret');
    expect(JSON.parse(init.body)).toEqual({ items: [{ food_id: 'food_032', quantity: 2, unit: 'large egg' }], preparation: 'homemade' });
  });
  it('uses multipart for photo analysis without setting a content-type boundary', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({ status: 'unavailable', items: [] }), { status: 200 }));
    vi.stubGlobal('fetch', fetcher);
    await api.analyze(new File(['photo'], 'meal.jpg', { type: 'image/jpeg' }), 'restaurant');
    const [url, init] = fetcher.mock.calls[0];
    expect(url).toBe('/api/v1/recognition/analyze');
    expect(init.body).toBeInstanceOf(FormData);
    expect(init.body.get('preparation')).toBe('restaurant');
    expect(new Headers(init.headers).get('Content-Type')).toBeNull();
  });
  it('uses the backend goals route and supported meal source', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({ energy_kcal: 1500 }), { status: 200 }));
    vi.stubGlobal('fetch', fetcher);
    await api.goals();
    expect(fetcher.mock.calls[0][0]).toBe('/api/v1/analytics/goals');
    await api.saveMeal([{ food_id: 'food_031', quantity: 1, unit: 'cup' }], 'homemade');
    expect(fetcher.mock.calls[1][0]).toBe('/api/v1/meals');
    expect(JSON.parse(fetcher.mock.calls[1][1].body).preparation).toBe('homemade');
  });
  it('updates and deletes only the selected meal through authenticated API paths', async () => {
    const fetcher = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ id: 17, revision: 2 }), { status: 200 })).mockResolvedValueOnce(new Response(null, { status: 204 }));
    vi.stubGlobal('fetch', fetcher);
    auth.set('meal-owner-token');
    await api.updateMeal(17, [{ food_id: 'food_031', quantity: 2, unit: 'cup' }], 'homemade');
    expect(fetcher.mock.calls[0][0]).toBe('/api/v1/meals/17');
    expect(fetcher.mock.calls[0][1].method).toBe('PATCH');
    expect(new Headers(fetcher.mock.calls[0][1].headers).get('Authorization')).toBe('Bearer meal-owner-token');
    expect(JSON.parse(fetcher.mock.calls[0][1].body).items).toEqual([{ food_id: 'food_031', quantity: 2, unit: 'cup' }]);
    await api.deleteMeal(17);
    expect(fetcher.mock.calls[1][0]).toBe('/api/v1/meals/17');
    expect(fetcher.mock.calls[1][1].method).toBe('DELETE');
  });
  it('requests DB-calculated explanations and user goal context without numeric model text', async () => {
    const fetcher = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ highlights: [], missing_nutrients: ['iron'], uncertainty: 'estimate', medical_notice: 'not medical' }), { status: 200 })).mockResolvedValueOnce(new Response(JSON.stringify({ status: 'insufficient_history', logged_days: 1, suggestions: [], note: 'More history needed' }), { status: 200 }));
    vi.stubGlobal('fetch', fetcher);
    const explanation = await api.explain([{ food_id: 'food_031', quantity: 1, unit: 'cup' }], 'homemade');
    expect(fetcher.mock.calls[0][0]).toBe('/api/v1/nutrition/explain');
    expect(JSON.parse(fetcher.mock.calls[0][1].body).items).toEqual([{ food_id: 'food_031', quantity: 1, unit: 'cup' }]);
    expect(explanation.missing_nutrients).toContain('iron');
    const context = await api.suggestions();
    expect(fetcher.mock.calls[1][0]).toBe('/api/v1/analytics/suggestions');
    expect(context.status).toBe('insufficient_history');
  });
  it('reports backend validation errors without inventing results', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: [{ msg: 'Invalid serving' }] }), { status: 422 })));
    await expect(api.searchFoods('apple')).rejects.toThrow('Invalid serving');
  });
});
