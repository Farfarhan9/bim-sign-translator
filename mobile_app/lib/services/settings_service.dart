import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// User Profile & Personalization settings.
/// Stored in Firestore (users/{uid}.settings) so they follow the user across
/// devices; the server URL is device-specific so it lives in SharedPreferences.
class AppSettings {
  final String language; // 'ms' or 'en'
  final double textScale; // 1.0 - 2.0
  final double speechRate; // 0.2 - 1.0
  final bool autoSpeak;
  final bool shareClips; // consent: keep my clips to improve the model

  const AppSettings({
    this.language = 'ms',
    this.textScale = 1.0,
    this.speechRate = 0.5,
    this.autoSpeak = true,
    this.shareClips = false,
  });

  AppSettings copyWith({String? language, double? textScale, double? speechRate,
          bool? autoSpeak, bool? shareClips}) =>
      AppSettings(
        language: language ?? this.language,
        textScale: textScale ?? this.textScale,
        speechRate: speechRate ?? this.speechRate,
        autoSpeak: autoSpeak ?? this.autoSpeak,
        shareClips: shareClips ?? this.shareClips,
      );

  Map<String, dynamic> toMap() => {
        'language': language,
        'textScale': textScale,
        'speechRate': speechRate,
        'autoSpeak': autoSpeak,
        'shareClips': shareClips,
      };

  factory AppSettings.fromMap(Map<String, dynamic>? m) {
    if (m == null) return const AppSettings();
    return AppSettings(
      language: m['language'] ?? 'ms',
      textScale: (m['textScale'] ?? 1.0).toDouble(),
      speechRate: (m['speechRate'] ?? 0.5).toDouble(),
      autoSpeak: m['autoSpeak'] ?? true,
      shareClips: m['shareClips'] ?? false,
    );
  }
}

class SettingsService {
  SettingsService._();
  static final instance = SettingsService._();

  final ValueNotifier<AppSettings> settings = ValueNotifier(const AppSettings());
  final ValueNotifier<String> serverUrl = ValueNotifier('');

  Future<void> loadServerUrl(String fallback) async {
    final p = await SharedPreferences.getInstance();
    serverUrl.value = p.getString('serverUrl') ?? fallback;
  }

  Future<void> setServerUrl(String url) async {
    url = url.trim().replaceAll(RegExp(r'/+$'), '');
    serverUrl.value = url;
    final p = await SharedPreferences.getInstance();
    await p.setString('serverUrl', url);
  }

  Future<void> loadFor(String uid) async {
    final doc = await FirebaseFirestore.instance.collection('users').doc(uid).get();
    settings.value = AppSettings.fromMap(
        (doc.data()?['settings'] as Map?)?.cast<String, dynamic>());
  }

  Future<void> save(String uid, AppSettings s) async {
    settings.value = s;
    await FirebaseFirestore.instance
        .collection('users')
        .doc(uid)
        .set({'settings': s.toMap()}, SetOptions(merge: true));
  }
}
