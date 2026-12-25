import React, { useState } from 'react';
import { SafeAreaView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { CaptureScreen } from './src/screens/CaptureScreen';
import { ChartsScreen } from './src/screens/ChartsScreen';
import { DiaryScreen } from './src/screens/DiaryScreen';
import { HomeScreen } from './src/screens/HomeScreen';
import { ProfileScreen } from './src/screens/ProfileScreen';

type TabKey = 'home' | 'diary' | 'add' | 'charts' | 'profile';

const TABS: { key: TabKey; label: string }[] = [
  { key: 'home', label: 'Home' },
  { key: 'diary', label: 'Diary' },
  { key: 'add', label: 'Add Meal' },
  { key: 'charts', label: 'Charts' },
  { key: 'profile', label: 'Profile' },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>('home');
  const [token, setToken] = useState<string | null>(null);
  const [email, setEmail] = useState<string | null>(null);

  return (
    <SafeAreaView style={styles.root}>
      <StatusBar style="dark" />
      <View style={styles.body}>
        {tab === 'home' ? (
          <HomeScreen token={token} onOpenCapture={() => setTab('add')} onOpenDiary={() => setTab('diary')} />
        ) : tab === 'diary' ? (
          <DiaryScreen token={token} />
        ) : tab === 'add' ? (
          <CaptureScreen token={token} onCancel={() => setTab('home')} onSaved={() => setTab('diary')} />
        ) : tab === 'charts' ? (
          <ChartsScreen token={token} />
        ) : (
          <ProfileScreen
            token={token}
            email={email}
            onAuth={(newToken, userEmail) => {
              setToken(newToken);
              setEmail(userEmail);
              setTab('home');
            }}
            onSignOut={() => {
              setToken(null);
              setEmail(null);
            }}
          />
        )}
      </View>

      <View style={styles.tabBar}>
        {TABS.map(t => (
          <TouchableOpacity key={t.key} style={styles.tabItem} onPress={() => setTab(t.key)}>
            <Text style={[styles.tabText, tab === t.key && styles.tabTextActive]}>{t.label}</Text>
          </TouchableOpacity>
        ))}
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#f6f8f6' },
  body: { flex: 1 },
  tabBar: { flexDirection: 'row', borderTopWidth: 1, borderTopColor: '#d9e3dd', backgroundColor: '#fff', paddingVertical: 10 },
  tabItem: { flex: 1, alignItems: 'center' },
  tabText: { fontSize: 12, color: '#5b6d65', fontWeight: '600' },
  tabTextActive: { color: '#1f6f50', fontWeight: '800' },
});
