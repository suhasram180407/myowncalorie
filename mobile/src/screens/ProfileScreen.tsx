import React, { useEffect, useState } from 'react';
import { ScrollView, StyleSheet, Text, TextInput, TouchableOpacity, View } from 'react-native';
import { API_BASE, mobileApi, SuggestionsResponse } from '../api';

export function ProfileScreen({
  token,
  email,
  onAuth,
  onSignOut,
}: {
  token: string | null;
  email: string | null;
  onAuth: (newToken: string, userEmail: string) => void;
  onSignOut: () => void;
}) {
  const [inputEmail, setInputEmail] = useState(email || '');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');
  const [suggestions, setSuggestions] = useState<SuggestionsResponse | null>(null);

  useEffect(() => {
    if (!token) {
      setSuggestions(null);
      return;
    }
    mobileApi.suggestions(token).then(setSuggestions).catch(() => setSuggestions(null));
  }, [token]);

  const submitAuth = async (mode: 'login' | 'register') => {
    if (!inputEmail.trim() || password.length < 8) {
      setMsg('Enter a valid email and a password of at least 8 characters.');
      return;
    }
    setBusy(true);
    setMsg('');
    try {
      const res =
        mode === 'login'
          ? await mobileApi.login(inputEmail.trim(), password)
          : await mobileApi.register(inputEmail.trim(), password);
      onAuth(res.access_token, inputEmail.trim());
      setPassword('');
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.heading}>Profile & Suggestions</Text>

      {token ? (
        <>
          <View style={styles.card}>
            <Text style={styles.cardTitle}>Signed in</Text>
            <Text style={styles.muted}>{email || 'MyOwnCal user'}</Text>
            <Text style={styles.hint}>Backend: {API_BASE}</Text>
            <TouchableOpacity style={styles.secondaryBtn} onPress={onSignOut}>
              <Text style={styles.secondaryText}>Sign out</Text>
            </TouchableOpacity>
          </View>

          <View style={styles.card}>
            <Text style={styles.cardTitle}>Personalized Food Suggestions</Text>
            {(suggestions?.suggestions || []).length === 0 ? (
              <Text style={styles.muted}>Log meals across a few days to receive goal-aware suggestions based on verified food composition data.</Text>
            ) : (
              (suggestions?.suggestions || []).map((s, i) => (
                <View key={i} style={styles.tipBox}>
                  <Text style={styles.tipTitle}>{s.title || s.food_name || 'Suggestion'}</Text>
                  {s.reason ? <Text style={styles.muted}>{s.reason}</Text> : null}
                </View>
              ))
            )}
          </View>
        </>
      ) : (
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Sign in or create account</Text>
          <TextInput
            style={styles.input}
            autoCapitalize="none"
            keyboardType="email-address"
            placeholder="Email address"
            value={inputEmail}
            onChangeText={setInputEmail}
          />
          <TextInput
            style={styles.input}
            secureTextEntry
            placeholder="Password (min 8 characters)"
            value={password}
            onChangeText={setPassword}
          />
          {msg ? <Text style={styles.err}>{msg}</Text> : null}
          <View style={styles.row}>
            <TouchableOpacity style={styles.primaryBtn} disabled={busy} onPress={() => void submitAuth('login')}>
              <Text style={styles.primaryText}>{busy ? 'Working…' : 'Sign in'}</Text>
            </TouchableOpacity>
            <TouchableOpacity style={styles.secondaryBtn} disabled={busy} onPress={() => void submitAuth('register')}>
              <Text style={styles.secondaryText}>Register</Text>
            </TouchableOpacity>
          </View>
          <Text style={styles.hint}>Backend: {API_BASE}</Text>
        </View>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: 20, gap: 14, backgroundColor: '#f6f8f6', flexGrow: 1 },
  heading: { fontSize: 26, fontWeight: '700', color: '#13201b' },
  card: { backgroundColor: '#fff', borderRadius: 14, padding: 16, gap: 10, borderWidth: 1, borderColor: '#dce6e0' },
  cardTitle: { fontSize: 16, fontWeight: '700', color: '#13201b' },
  muted: { fontSize: 14, color: '#4c5d56', lineHeight: 20 },
  hint: { fontSize: 12, color: '#6b7d75' },
  input: { borderWidth: 1, borderColor: '#c3d3cb', borderRadius: 10, padding: 11, backgroundColor: '#fafcfa' },
  row: { flexDirection: 'row', gap: 10 },
  primaryBtn: { flex: 1, backgroundColor: '#1f6f50', paddingVertical: 12, borderRadius: 12, alignItems: 'center' },
  primaryText: { color: '#fff', fontWeight: '700' },
  secondaryBtn: { flex: 1, backgroundColor: '#e2eae5', paddingVertical: 12, borderRadius: 12, alignItems: 'center' },
  secondaryText: { color: '#13201b', fontWeight: '700' },
  tipBox: { backgroundColor: '#eef5f1', padding: 10, borderRadius: 10, gap: 2 },
  tipTitle: { fontSize: 14, fontWeight: '700', color: '#144432' },
  err: { color: '#8f2424', fontSize: 13 },
});
