import React, { useEffect, useState } from 'react';
import { ActivityIndicator, Alert, RefreshControl, ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { MealRecord, MealType, mobileApi } from '../api';

const GROUPS: MealType[] = ['breakfast', 'lunch', 'dinner', 'snack'];

export function DiaryScreen({ token }: { token: string | null }) {
  const [meals, setMeals] = useState<MealRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');
  const [explanation, setExplanation] = useState<Record<number, string>>({});

  const load = async () => {
    if (!token) {
      setMeals([]);
      return;
    }
    setLoading(true);
    setErr('');
    try {
      const list = await mobileApi.meals(token);
      setMeals(Array.isArray(list) ? list : []);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [token]);

  const handleDelete = (id: number) => {
    Alert.alert('Delete meal?', 'This removes the logged meal and its snapshot from your diary.', [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Delete',
        style: 'destructive',
        onPress: async () => {
          try {
            await mobileApi.deleteMeal(token, id);
            setMeals(prev => prev.filter(m => m.id !== id));
          } catch (e) {
            setErr((e as Error).message);
          }
        },
      },
    ]);
  };

  const handleExplain = async (id: number) => {
    try {
      const res = await mobileApi.mealExplanation(token, id);
      setExplanation(prev => ({
        ...prev,
        [id]: res.summary || 'Calculated deterministically from verified food composition data.',
      }));
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  return (
    <ScrollView
      contentContainerStyle={styles.container}
      refreshControl={<RefreshControl refreshing={loading} onRefresh={() => void load()} />}
    >
      <Text style={styles.heading}>Meal Diary</Text>
      {!token ? (
        <View style={styles.emptyCard}>
          <Text style={styles.emptyTitle}>Sign in required</Text>
          <Text style={styles.muted}>Sign in from the Profile tab to view your logged breakfast, lunch, dinner, and snacks.</Text>
        </View>
      ) : loading && meals.length === 0 ? (
        <ActivityIndicator color="#1f6f50" style={{ marginVertical: 20 }} />
      ) : err ? (
        <View style={styles.errorBox}><Text style={styles.errorText}>{err}</Text></View>
      ) : meals.length === 0 ? (
        <View style={styles.emptyCard}>
          <Text style={styles.emptyTitle}>No meals logged yet</Text>
          <Text style={styles.muted}>Use “Add Meal” to scan a photo, barcode, label, voice note, or search foods manually.</Text>
        </View>
      ) : (
        GROUPS.map(group => {
          const items = meals.filter(m => (m.meal_type || 'snack') === group);
          if (items.length === 0) return null;
          return (
            <View key={group} style={styles.section}>
              <Text style={styles.sectionTitle}>{group}</Text>
              {items.map(m => (
                <View key={m.id} style={styles.card}>
                  <View style={styles.cardHeader}>
                    <Text style={styles.cardTitle}>{m.name || `Meal #${m.id}`}</Text>
                    <Text style={styles.kcal}>
                      {m.totals?.energy_kcal != null ? `${Math.round(m.totals.energy_kcal)} kcal` : '— kcal'}
                    </Text>
                  </View>
                  {explanation[m.id] ? <Text style={styles.explain}>{explanation[m.id]}</Text> : null}
                  <View style={styles.cardActions}>
                    <TouchableOpacity style={styles.smallBtn} onPress={() => void handleExplain(m.id)}>
                      <Text style={styles.smallBtnText}>Insights</Text>
                    </TouchableOpacity>
                    <TouchableOpacity style={styles.deleteBtn} onPress={() => handleDelete(m.id)}>
                      <Text style={styles.deleteText}>Delete</Text>
                    </TouchableOpacity>
                  </View>
                </View>
              ))}
            </View>
          );
        })
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: 20, gap: 14, backgroundColor: '#f6f8f6', flexGrow: 1 },
  heading: { fontSize: 26, fontWeight: '700', color: '#13201b' },
  section: { gap: 8 },
  sectionTitle: { fontSize: 13, fontWeight: '700', textTransform: 'uppercase', color: '#1f6f50', letterSpacing: 0.8 },
  card: { backgroundColor: '#fff', borderRadius: 14, padding: 14, gap: 8, borderWidth: 1, borderColor: '#dce6e0' },
  cardHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  cardTitle: { fontSize: 16, fontWeight: '700', color: '#13201b' },
  kcal: { fontSize: 14, fontWeight: '700', color: '#1f6f50' },
  explain: { fontSize: 13, color: '#31453d', backgroundColor: '#eef5f1', padding: 8, borderRadius: 8 },
  cardActions: { flexDirection: 'row', gap: 8 },
  smallBtn: { backgroundColor: '#e2eae5', paddingVertical: 6, paddingHorizontal: 12, borderRadius: 8 },
  smallBtnText: { fontSize: 12, fontWeight: '600', color: '#13201b' },
  deleteBtn: { backgroundColor: '#fdecec', paddingVertical: 6, paddingHorizontal: 12, borderRadius: 8 },
  deleteText: { fontSize: 12, fontWeight: '600', color: '#8f2424' },
  emptyCard: { backgroundColor: '#fff', borderRadius: 14, padding: 18, gap: 6, borderWidth: 1, borderColor: '#dce6e0' },
  emptyTitle: { fontSize: 16, fontWeight: '700', color: '#13201b' },
  muted: { fontSize: 14, color: '#4c5d56', lineHeight: 20 },
  errorBox: { backgroundColor: '#fdecec', padding: 12, borderRadius: 12 },
  errorText: { color: '#8f2424', fontSize: 13 },
});
