import React, { useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Image,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { CameraView, useCameraPermissions, type BarcodeScanningResult } from 'expo-camera';
import { Audio } from 'expo-av';
import * as ImagePicker from 'expo-image-picker';
import { FoodItem, MealType, mobileApi } from '../api';

type ScanMode = 'food' | 'barcode' | 'label' | 'voice' | 'manual';
const MEAL_TYPES: MealType[] = ['breakfast', 'lunch', 'dinner', 'snack'];

interface DraftMealItem {
  food_id: string;
  food_name: string;
  quantity: number;
  unit: string;
}

export function CaptureScreen({
  token,
  onCancel,
  onSaved,
}: {
  token: string | null;
  onCancel: () => void;
  onSaved?: () => void;
}) {
  const [camPerm, requestCamPerm] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);
  const [mode, setMode] = useState<ScanMode>('food');
  const [mealType, setMealType] = useState<MealType>('breakfast');
  const [photoUri, setPhotoUri] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');
  const [lastBarcode, setLastBarcode] = useState<string | null>(null);
  const [recording, setRecording] = useState<Audio.Recording | null>(null);
  const [voiceText, setVoiceText] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState<FoodItem[]>([]);
  const [draftItems, setDraftItems] = useState<DraftMealItem[]>([]);

  const handleCapture = async () => {
    if (!cameraRef.current) return;
    try {
      const pic = await cameraRef.current.takePictureAsync({ quality: 0.85 });
      if (pic?.uri) {
        setPhotoUri(pic.uri);
        setStatusMsg('');
      }
    } catch {
      setStatusMsg('Could not capture photo. Please try again.');
    }
  };

  const handleGallery = async () => {
    const res = await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'], quality: 0.85 });
    if (!res.canceled && res.assets[0]?.uri) {
      setPhotoUri(res.assets[0].uri);
      setStatusMsg('');
    }
  };

  const handleBarcodeScanned = async (result: BarcodeScanningResult) => {
    if (mode !== 'barcode' || busy) return;
    const code = result.data?.trim();
    if (!code || code === lastBarcode) return;
    setLastBarcode(code);
    setBusy(true);
    try {
      const lookup = await mobileApi.lookupBarcode(token, code);
      if (lookup.found && lookup.product) {
        setStatusMsg(`Found: ${lookup.product.name || code} (${lookup.source}). Review nutrition before saving.`);
      } else {
        setStatusMsg(`No product found for barcode ${code}. You can search or add it manually.`);
      }
    } catch (e) {
      setStatusMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleAnalyze = async () => {
    if (!photoUri) return;
    setBusy(true);
    setStatusMsg('');
    try {
      if (mode === 'label') {
        const ocr = await mobileApi.scanLabelImage(token, photoUri);
        const cal = ocr.nutrients.energy_kcal != null ? `${ocr.nutrients.energy_kcal} kcal` : 'unavailable';
        const prot = ocr.nutrients.protein_g != null ? `${ocr.nutrients.protein_g} g` : 'unavailable';
        setStatusMsg(`Label basis: ${ocr.basis}. Energy: ${cal}, Protein: ${prot}. Please verify before saving.`);
        return;
      }
      const gate = await mobileApi.checkFoodGate(token, photoUri);
      if (!gate.accepted) {
        setStatusMsg(gate.user_message);
        return;
      }
      const prev = await mobileApi.previewMeal(token, photoUri);
      setStatusMsg(prev.warning);
    } catch (e) {
      setStatusMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const toggleVoice = async () => {
    if (recording) {
      setBusy(true);
      try {
        await recording.stopAndUnloadAsync();
        const uri = recording.getURI();
        setRecording(null);
        if (uri) {
          const res = await mobileApi.transcribeVoice(token, uri);
          if (res.meal_type && MEAL_TYPES.includes(res.meal_type as MealType)) {
            setMealType(res.meal_type as MealType);
          }
          if (res.matched_items.length > 0) {
            setDraftItems(prev => [...prev, ...res.matched_items.map(i => ({ food_id: i.food_id, food_name: i.food_name, quantity: i.quantity, unit: i.unit }))]);
          }
          setStatusMsg(`Heard: "${res.transcript || 'No speech detected'}" (${res.matched_items.length} item(s) matched).`);
        }
      } catch (e) {
        setStatusMsg((e as Error).message);
      } finally {
        setBusy(false);
      }
      return;
    }
    const perm = await Audio.requestPermissionsAsync();
    if (!perm.granted) {
      Alert.alert('Microphone permission denied', 'Enable microphone access in Settings to log meals by voice.');
      return;
    }
    await Audio.setAudioModeAsync({ allowsRecordingIOS: true, playsInSilentModeIOS: true });
    const { recording: rec } = await Audio.Recording.createAsync(Audio.RecordingOptionsPresets.HIGH_QUALITY);
    setRecording(rec);
    setStatusMsg('Recording… tap Stop Voice when finished.');
  };

  const handleParseVoiceText = async () => {
    if (!voiceText.trim()) return;
    setBusy(true);
    try {
      const res = await mobileApi.parseVoiceText(token, voiceText.trim());
      if (res.meal_type && MEAL_TYPES.includes(res.meal_type as MealType)) {
        setMealType(res.meal_type as MealType);
      }
      if (res.edit_command?.action === 'remove') {
        const target = (res.edit_command.target_food || '').toLowerCase();
        setDraftItems(prev => prev.filter(it => !it.food_name.toLowerCase().includes(target)));
        setStatusMsg(`Removed items matching "${target}".`);
      } else if (res.matched_items.length > 0) {
        setDraftItems(prev => [...prev, ...res.matched_items.map(i => ({ food_id: i.food_id, food_name: i.food_name, quantity: i.quantity, unit: i.unit }))]);
        setStatusMsg(`Added ${res.matched_items.length} item(s) for review.`);
      } else {
        setStatusMsg('No catalog matches found. Try simpler food names or manual search.');
      }
    } catch (e) {
      setStatusMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleSearch = async () => {
    if (!searchQuery.trim()) return;
    setBusy(true);
    try {
      const items = await mobileApi.searchFoods(token, searchQuery.trim());
      setSearchResults(Array.isArray(items) ? items : []);
      if (!items.length) setStatusMsg('No matching foods found.');
    } catch (e) {
      setStatusMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleSaveMeal = async () => {
    if (!token) {
      setStatusMsg('Please sign in from the Profile tab before saving meals.');
      return;
    }
    if (draftItems.length === 0) return;
    setBusy(true);
    try {
      await mobileApi.createMeal(token, {
        name: `${mealType[0].toUpperCase()}${mealType.slice(1)} meal`,
        meal_type: mealType,
        items: draftItems.map(d => ({ food_id: d.food_id, quantity: d.quantity, unit: d.unit })),
      });
      setDraftItems([]);
      setStatusMsg('Meal saved to your diary.');
      onSaved?.();
    } catch (e) {
      setStatusMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const cameraMode = mode === 'food' || mode === 'barcode' || mode === 'label';

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.eyebrow}>MYOWNCAL ADD MEAL</Text>
      <View style={styles.row}>
        {([
          ['food', 'Photo'],
          ['barcode', 'Barcode'],
          ['label', 'Label'],
          ['voice', 'Voice'],
          ['manual', 'Search'],
        ] as [ScanMode, string][]).map(([key, label]) => (
          <TouchableOpacity
            key={key}
            style={[styles.chip, mode === key && styles.chipActive]}
            onPress={() => {
              setMode(key);
              setPhotoUri(null);
              setStatusMsg('');
            }}
          >
            <Text style={[styles.chipText, mode === key && styles.chipTextActive]}>{label}</Text>
          </TouchableOpacity>
        ))}
      </View>

      <View style={styles.row}>
        {MEAL_TYPES.map(mt => (
          <TouchableOpacity key={mt} style={[styles.pill, mealType === mt && styles.pillActive]} onPress={() => setMealType(mt)}>
            <Text style={styles.pillText}>{mt}</Text>
          </TouchableOpacity>
        ))}
      </View>

      {cameraMode ? (
        !camPerm ? (
          <ActivityIndicator color="#1f6f50" style={{ marginVertical: 20 }} />
        ) : !camPerm.granted ? (
          <View style={styles.permCard}>
            <Text style={styles.title}>Camera access needed</Text>
            <Text style={styles.sub}>Allow camera access to scan meals, barcodes, and nutrition labels.</Text>
            <TouchableOpacity style={styles.primaryBtn} onPress={requestCamPerm}>
              <Text style={styles.primaryText}>Grant camera permission</Text>
            </TouchableOpacity>
          </View>
        ) : (
          <>
            {photoUri ? (
              <Image source={{ uri: photoUri }} style={styles.preview} />
            ) : (
              <CameraView
                ref={cameraRef}
                style={styles.preview}
                facing="back"
                onBarcodeScanned={mode === 'barcode' ? handleBarcodeScanned : undefined}
              />
            )}
            <View style={styles.actions}>
              {photoUri ? (
                <>
                  <TouchableOpacity style={styles.primaryBtn} disabled={busy} onPress={() => void handleAnalyze()}>
                    <Text style={styles.primaryText}>{busy ? 'Analyzing…' : mode === 'label' ? 'Read nutrition label' : 'Analyze photograph'}</Text>
                  </TouchableOpacity>
                  <View style={styles.row}>
                    <TouchableOpacity style={styles.secondaryBtn} onPress={() => setPhotoUri(null)}><Text style={styles.secondaryText}>Retake</Text></TouchableOpacity>
                    <TouchableOpacity style={styles.secondaryBtn} onPress={() => void handleGallery()}><Text style={styles.secondaryText}>Replace</Text></TouchableOpacity>
                    <TouchableOpacity style={styles.secondaryBtn} onPress={() => { setPhotoUri(null); setStatusMsg(''); }}><Text style={styles.secondaryText}>Remove</Text></TouchableOpacity>
                  </View>
                </>
              ) : (
                <View style={styles.row}>
                  <TouchableOpacity style={styles.primaryBtn} onPress={() => void handleCapture()}><Text style={styles.primaryText}>Capture</Text></TouchableOpacity>
                  <TouchableOpacity style={styles.secondaryBtn} onPress={() => void handleGallery()}><Text style={styles.secondaryText}>Gallery</Text></TouchableOpacity>
                </View>
              )}
            </View>
          </>
        )
      ) : null}

      {mode === 'voice' ? (
        <View style={styles.card}>
          <Text style={styles.title}>Voice Meal Logging (EN / TA / ML)</Text>
          <Text style={styles.sub}>Say e.g. “three idlis and one vada for breakfast” or type/edit below.</Text>
          <TouchableOpacity style={[styles.primaryBtn, recording && styles.recBtn]} disabled={busy} onPress={() => void toggleVoice()}>
            <Text style={styles.primaryText}>{recording ? 'Stop Recording & Transcribe' : 'Start Microphone'}</Text>
          </TouchableOpacity>
          <TextInput
            style={styles.input}
            placeholder="Or type spoken meal (e.g. 2 idli and 1 bowl sambar)"
            value={voiceText}
            onChangeText={setVoiceText}
          />
          <TouchableOpacity style={styles.secondaryBtn} disabled={busy} onPress={() => void handleParseVoiceText()}>
            <Text style={styles.secondaryText}>Parse Meal Text</Text>
          </TouchableOpacity>
        </View>
      ) : null}

      {mode === 'manual' ? (
        <View style={styles.card}>
          <Text style={styles.title}>Search Verified Foods</Text>
          <View style={styles.searchRow}>
            <TextInput
              style={[styles.input, { flex: 1 }]}
              placeholder="Search idli, dosa, rice, sambar…"
              value={searchQuery}
              onChangeText={setSearchQuery}
            />
            <TouchableOpacity style={styles.primaryBtn} disabled={busy} onPress={() => void handleSearch()}>
              <Text style={styles.primaryText}>Go</Text>
            </TouchableOpacity>
          </View>
          {searchResults.map(f => (
            <TouchableOpacity
              key={f.id}
              style={styles.resultRow}
              onPress={() => {
                setDraftItems(prev => [...prev, { food_id: f.id, food_name: f.name, quantity: 1, unit: 'serving' }]);
                setStatusMsg(`Added ${f.name} to review list.`);
              }}
            >
              <Text style={styles.resultName}>{f.name}</Text>
              <Text style={styles.addTag}>+ Add</Text>
            </TouchableOpacity>
          ))}
        </View>
      ) : null}

      {statusMsg ? <Text style={styles.notice}>{statusMsg}</Text> : null}

      {draftItems.length > 0 ? (
        <View style={styles.card}>
          <Text style={styles.title}>Review & Confirm ({mealType})</Text>
          {draftItems.map((it, idx) => (
            <View key={`${it.food_id}-${idx}`} style={styles.draftRow}>
              <Text style={styles.resultName}>{it.quantity} {it.unit} · {it.food_name}</Text>
              <TouchableOpacity onPress={() => setDraftItems(prev => prev.filter((_, j) => j !== idx))}>
                <Text style={styles.removeTag}>Remove</Text>
              </TouchableOpacity>
            </View>
          ))}
          <TouchableOpacity style={styles.primaryBtn} disabled={busy} onPress={() => void handleSaveMeal()}>
            <Text style={styles.primaryText}>Save Meal to Diary</Text>
          </TouchableOpacity>
        </View>
      ) : null}

      <TouchableOpacity style={styles.ghostBtn} onPress={onCancel}>
        <Text style={styles.ghostText}>Cancel</Text>
      </TouchableOpacity>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: 16, gap: 12, backgroundColor: '#f6f8f6', flexGrow: 1 },
  eyebrow: { fontSize: 12, fontWeight: '700', color: '#1f6f50', letterSpacing: 1 },
  title: { fontSize: 17, fontWeight: '700', color: '#13201b' },
  sub: { fontSize: 13, color: '#4c5d56', lineHeight: 19 },
  row: { flexDirection: 'row', gap: 8, flexWrap: 'wrap' },
  searchRow: { flexDirection: 'row', gap: 8, alignItems: 'center' },
  chip: { paddingVertical: 8, paddingHorizontal: 12, borderRadius: 20, backgroundColor: '#e2eae5' },
  chipActive: { backgroundColor: '#1f6f50' },
  chipText: { color: '#1f362c', fontWeight: '600', fontSize: 13 },
  chipTextActive: { color: '#fff' },
  pill: { paddingVertical: 5, paddingHorizontal: 11, borderRadius: 14, borderWidth: 1, borderColor: '#c3d3cb' },
  pillActive: { backgroundColor: '#d9eee4', borderColor: '#1f6f50' },
  pillText: { textTransform: 'capitalize', fontSize: 12, color: '#1f362c' },
  preview: { width: '100%', height: 290, borderRadius: 16, overflow: 'hidden', backgroundColor: '#13201b' },
  card: { backgroundColor: '#fff', borderRadius: 14, padding: 14, gap: 10, borderWidth: 1, borderColor: '#dce6e0' },
  permCard: { backgroundColor: '#fff', borderRadius: 14, padding: 20, gap: 10, alignItems: 'center', borderWidth: 1, borderColor: '#dce6e0' },
  input: { borderWidth: 1, borderColor: '#c3d3cb', borderRadius: 10, padding: 10, backgroundColor: '#fafcfa' },
  resultRow: { flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: '#edf2ef' },
  draftRow: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingVertical: 4 },
  resultName: { fontSize: 14, color: '#13201b', flex: 1 },
  addTag: { fontSize: 13, fontWeight: '700', color: '#1f6f50' },
  removeTag: { fontSize: 12, fontWeight: '700', color: '#8f2424' },
  notice: { backgroundColor: '#e8f3ee', color: '#144432', padding: 10, borderRadius: 10, fontSize: 13 },
  actions: { gap: 10 },
  primaryBtn: { backgroundColor: '#1f6f50', paddingVertical: 12, paddingHorizontal: 18, borderRadius: 12, alignItems: 'center' },
  primaryText: { color: '#fff', fontWeight: '700' },
  recBtn: { backgroundColor: '#a62626' },
  secondaryBtn: { backgroundColor: '#e2eae5', paddingVertical: 10, paddingHorizontal: 14, borderRadius: 12, alignItems: 'center' },
  secondaryText: { color: '#13201b', fontWeight: '600' },
  ghostBtn: { paddingVertical: 8, alignItems: 'center' },
  ghostText: { color: '#4c5d56', fontWeight: '600' },
});
