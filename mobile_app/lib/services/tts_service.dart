import 'package:flutter_tts/flutter_tts.dart';

import 'settings_service.dart';

/// Language Output module: speech.
class TtsService {
  TtsService._();
  static final instance = TtsService._();
  final FlutterTts _tts = FlutterTts();
  String? _lang;

  Future<void> _prepare() async {
    final s = SettingsService.instance.settings.value;
    final want = s.language == 'en' ? 'en-US' : 'ms-MY';
    if (_lang != want) {
      // Malay voice may be missing on some phones -> fall back to Indonesian
      // (very close pronunciation) and finally English.
      for (final l in s.language == 'en' ? ['en-US'] : ['ms-MY', 'id-ID', 'en-US']) {
        final ok = await _tts.isLanguageAvailable(l);
        if (ok == true || ok == 1) {
          await _tts.setLanguage(l);
          break;
        }
      }
      _lang = want;
    }
    await _tts.setSpeechRate(s.speechRate);
  }

  Future<void> speak(String text) async {
    if (text.isEmpty) return;
    await _prepare();
    await _tts.stop();
    await _tts.speak(text);
  }
}
