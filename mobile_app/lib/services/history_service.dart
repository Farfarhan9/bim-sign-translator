import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_auth/firebase_auth.dart';

import '../models/recognition_result.dart';

/// Recognition History & Favorites (Firestore: users/{uid}/history).
class HistoryService {
  HistoryService._();
  static final instance = HistoryService._();

  CollectionReference<Map<String, dynamic>> get _col => FirebaseFirestore.instance
      .collection('users')
      .doc(FirebaseAuth.instance.currentUser!.uid)
      .collection('history');

  Future<void> add(RecognitionResult r) async {
    final b = r.best!;
    await _col.add({
      'label': b.label,
      'textMs': b.textMs,
      'textEn': b.textEn,
      'confidence': b.confidence,
      'predictionId': r.predictionId,
      'favorite': false,
      'createdAt': FieldValue.serverTimestamp(),
    });
  }

  /// Newest first. Search and the favourites filter are applied in the UI
  /// (avoids needing extra Firestore composite indexes).
  Stream<QuerySnapshot<Map<String, dynamic>>> stream() =>
      _col.orderBy('createdAt', descending: true).limit(300).snapshots();

  Future<void> setFavorite(String id, bool fav) => _col.doc(id).update({'favorite': fav});

  Future<void> delete(String id) => _col.doc(id).delete();

  Future<void> clearAll() async {
    final snap = await _col.get();
    final batch = FirebaseFirestore.instance.batch();
    for (final d in snap.docs) {
      batch.delete(d.reference);
    }
    await batch.commit();
  }
}
