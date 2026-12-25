import React, { useEffect, useState } from 'react';
import { ActivityIndicator, RefreshControl, ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { AnalyticsSummary, mobileApi } from '../api';

function fmt(val: number | null | undefined, unit: string): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${Math.round(val * 10) / 10} ${unit}`;
}

export function HomeScreen({
  token,
  onOpenCapture,
  onOpenDiary,
}: {
  token: string | null;
  onOpenCapture: () => void;
  onOpenDiary: () => void;
}) {
  const [data, setData] = useState<AnalyticsSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');

  const load = async () => {
    if (!token) {
      setData(null);
      return;
    }
    setLoading(true);
    setErr('');
    try {
      const res = await mobileApi.dailyAnalytics(token);
      setData(res);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [token]);

  const totals = data?.totals || {};

  return (
    <ScrollView
      contentContainerStyle={styles.container}
      refreshControl={<RefreshControl refreshing={loading} onRefresh={() => void load()} />}
    >
      <Text style={styles.brand}>MyOwnCal.</Text>
      <Text style={styles.heading}>Today’s Nutrition</Text>

      {!token ? (
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Sign in to track your meals</Text>
          <Text style={styles.muted}>
            Open Profile to sign in or create an account. Missing nutrient values are always shown as unavailable (—), never zero.
          </Text>
        </View>
      ) : loading && !data ? (
        <ActivityIndicator color="#1f6f50" style={{ marginVertical: 20 }} />
      ) : err ? (
        <View style={styles.errorBox}>
          <Text style={styles.errorText}>{err}</Text>
        </View>
      ) : (
        <>
          <View style={styles.heroCard}>
            <Text style={styles.heroLabel}>Energy Logged Today</Text>
            <Text style={styles.heroValue}>{fmt(totals.energy_kcal ?? totals.calories, 'kcal')}</Text>
            <View style={styles.macroRow}>
              <View style={styles.macroCell}>
                <Text style={styles.macroLabel}>Protein</Text>
                <Text style={styles.macroVal}>{fmt(totals.protein_g, 'g')}</Text>
              </View>
              <View style={styles.macroCell}>
                <Text style={styles.macroLabel}>Carbs</Text>
                <Text style={styles.macroVal}>{fmt(totals.carbohydrate_g ?? totals.carb_g, 'g')}</Text>
              </View>
              <View style={styles.macroCell}>
                <Text style={styles.macroLabel}>Fat</Text>
                <Text style={styles.macroVal}>{fmt(totals.fat_g, 'g')}</Text>
              </View>
              <View style={styles.macroCell}>
                <Text style={styles.macroLabel}>Fiber</Text>
                <Text style={styles.macroVal}>{fmt(totals.fiber_g, 'g')}</Text>
              </View>
            </View>
          </View>

          <View style={styles.card}>
            <Text style={styles.cardTitle}>Micronutrients Snapshot</Text>
            <Text style={styles.muted}>
              Calcium: {fmt(totals.calcium_mg, 'mg')} · Iron: {fmt(totals.iron_mg, 'mg')} · Sodium: {fmt(totals.sodium_mg, 'mg')}
            </Text>
            <Text style={styles.hint}>Values marked “—” are unavailable in verified source records.</Text>
          </View>
        </>
      )}

      <View style={styles.actionRow}>
        <TouchableOpacity style={styles.primaryBtn} onPress={onOpenCapture}>
          <Text style={styles.primaryText}>Add Meal</Text>
        </TouchableOpacity>
        <TouchableOpacity style={styles.secondaryBtn} onPress={onOpenDiary}>
          <Text style={styles.secondaryText}>Open Diary</Text>
        </TouchableOpacity>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: 20, gap: 14, backgroundColor: '#f6f8f6', flexGrow: 1 },
  brand: { fontSize: 16, fontWeight: '800', color: '#1f6f50' },
  heading: { fontSize: 26, fontWeight: '700', color: '#13201b' },
  heroCard: { backgroundColor: '#1f6f50', borderRadius: 18, padding: 18, gap: 10 },
  heroLabel: { color: '#cfe9dc', fontSize: 13, fontWeight: '600' },
  heroValue: { color: '#fff', fontSize: 34, fontWeight: '800' },
  macroRow: { flexDirection: 'row', justifyContent: 'space-between', marginTop: 4 },
  macroCell: { alignItems: 'center' },
  macroLabel: { color: '#cfe9dc', fontSize: 12 },
  macroVal: { color: '#fff', fontSize: 15, fontWeight: '700' },
  card: { backgroundColor: '#fff', borderRadius: 14, padding: 16, gap: 6, borderWidth: 1, borderColor: '#dce6e0' },
  cardTitle: { fontSize: 16, fontWeight: '700', color: '#13201b' },
  muted: { fontSize: 14, color: '#4c5d56', lineHeight: 20 },
  hint: { fontSize: 12, color: '#6b7d75' },
  errorBox: { backgroundColor: '#fdecec', padding: 12, borderRadius: 12 },
  errorText: { color: '#8f2424', fontSize: 13 },
  actionRow: { flexDirection: 'row', gap: 10, marginTop: 4 },
  primaryBtn: { flex: 1, backgroundColor: '#1f6f50', paddingVertical: 13, borderRadius: 12, alignItems: 'center' },
  primaryText: { color: '#fff', fontWeight: '700' },
  secondaryBtn: { flex: 1, backgroundColor: '#e2eae5', paddingVertical: 13, borderRadius: 12, alignItems: 'center' },
  secondaryText: { color: '#13201b', fontWeight: '700' },
});
