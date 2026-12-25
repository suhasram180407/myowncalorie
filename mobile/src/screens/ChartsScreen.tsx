import React, { useEffect, useState } from 'react';
import { ActivityIndicator, ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { AnalyticsSummary, mobileApi } from '../api';

type RangeKey = 'daily' | 'weekly' | 'monthly';

function showVal(v: number | null | undefined, unit: string): string {
  return v === null || v === undefined || Number.isNaN(v) ? '—' : `${Math.round(v * 10) / 10} ${unit}`;
}

export function ChartsScreen({ token }: { token: string | null }) {
  const [range, setRange] = useState<RangeKey>('weekly');
  const [data, setData] = useState<AnalyticsSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');

  useEffect(() => {
    if (!token) {
      setData(null);
      return;
    }
    let active = true;
    setLoading(true);
    setErr('');
    const fn =
      range === 'daily'
        ? mobileApi.dailyAnalytics(token)
        : range === 'weekly'
          ? mobileApi.weeklyAnalytics(token)
          : mobileApi.monthlyAnalytics(token);
    fn.then(res => {
      if (active) setData(res);
    })
      .catch(e => {
        if (active) setErr((e as Error).message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [token, range]);

  const totals = data?.totals || {};
  const series = data?.daily_series || [];
  const maxCal = Math.max(1, ...series.map(s => Number(s.calories || 0)));

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.heading}>Progress & Trends</Text>
      <View style={styles.row}>
        {(['daily', 'weekly', 'monthly'] as RangeKey[]).map(r => (
          <TouchableOpacity key={r} style={[styles.chip, range === r && styles.chipActive]} onPress={() => setRange(r)}>
            <Text style={[styles.chipText, range === r && styles.chipTextActive]}>{r}</Text>
          </TouchableOpacity>
        ))}
      </View>

      {!token ? (
        <View style={styles.card}>
          <Text style={styles.cardTitle}>No account connected</Text>
          <Text style={styles.muted}>Sign in from Profile to view daily, weekly, and monthly calorie and nutrient trends.</Text>
        </View>
      ) : loading ? (
        <ActivityIndicator color="#1f6f50" style={{ marginVertical: 20 }} />
      ) : err ? (
        <View style={styles.errorBox}><Text style={styles.errorText}>{err}</Text></View>
      ) : (
        <>
          <View style={styles.card}>
            <Text style={styles.cardTitle}>Summary ({range})</Text>
            <Text style={styles.metric}>Energy: {showVal(totals.energy_kcal ?? totals.calories, 'kcal')}</Text>
            <Text style={styles.metric}>Protein: {showVal(totals.protein_g, 'g')}</Text>
            <Text style={styles.metric}>Carbs: {showVal(totals.carbohydrate_g ?? totals.carb_g, 'g')}</Text>
            <Text style={styles.metric}>Fat: {showVal(totals.fat_g, 'g')}</Text>
            <Text style={styles.metric}>Fiber: {showVal(totals.fiber_g, 'g')}</Text>
            <Text style={styles.metric}>Sodium: {showVal(totals.sodium_mg, 'mg')}</Text>
          </View>

          <View style={styles.card}>
            <Text style={styles.cardTitle}>Energy Trend</Text>
            {series.length === 0 ? (
              <Text style={styles.muted}>Log a few meals to see your energy trend chart.</Text>
            ) : (
              series.map(pt => (
                <View key={pt.date} style={styles.barRow}>
                  <Text style={styles.barLabel}>{pt.date.slice(5)}</Text>
                  <View style={styles.barTrack}>
                    <View style={[styles.barFill, { width: `${Math.min(100, Math.round((Number(pt.calories || 0) / maxCal) * 100))}%` }]} />
                  </View>
                  <Text style={styles.barVal}>{pt.calories != null ? Math.round(pt.calories) : '—'}</Text>
                </View>
              ))
            )}
          </View>
        </>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: 20, gap: 14, backgroundColor: '#f6f8f6', flexGrow: 1 },
  heading: { fontSize: 26, fontWeight: '700', color: '#13201b' },
  row: { flexDirection: 'row', gap: 8 },
  chip: { paddingVertical: 8, paddingHorizontal: 14, borderRadius: 20, backgroundColor: '#e2eae5' },
  chipActive: { backgroundColor: '#1f6f50' },
  chipText: { textTransform: 'capitalize', color: '#1f362c', fontWeight: '600' },
  chipTextActive: { color: '#fff' },
  card: { backgroundColor: '#fff', borderRadius: 14, padding: 16, gap: 8, borderWidth: 1, borderColor: '#dce6e0' },
  cardTitle: { fontSize: 16, fontWeight: '700', color: '#13201b' },
  metric: { fontSize: 14, color: '#273a32' },
  muted: { fontSize: 14, color: '#4c5d56', lineHeight: 20 },
  barRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  barLabel: { width: 42, fontSize: 12, color: '#4c5d56' },
  barTrack: { flex: 1, height: 10, backgroundColor: '#e5ede9', borderRadius: 5, overflow: 'hidden' },
  barFill: { height: 10, backgroundColor: '#1f6f50', borderRadius: 5 },
  barVal: { width: 38, fontSize: 12, textAlign: 'right', color: '#13201b', fontWeight: '600' },
  errorBox: { backgroundColor: '#fdecec', padding: 12, borderRadius: 12 },
  errorText: { color: '#8f2424', fontSize: 13 },
});
