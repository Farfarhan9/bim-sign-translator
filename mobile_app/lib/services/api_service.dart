import 'dart:convert';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:http/http.dart' as http;

import '../models/recognition_result.dart';
import 'settings_service.dart';

/// Talks to the Flask backend.
class ApiService {
  ApiService._();
  static final instance = ApiService._();

  String get _base => '${SettingsService.instance.serverUrl.value}/api';

  Future<Map<String, String>> _authHeaders() async {
    final token = await FirebaseAuth.instance.currentUser?.getIdToken();
    return token == null ? {} : {'Authorization': 'Bearer $token'};
  }

  Future<bool> health() async {
    try {
      final r = await http.get(Uri.parse('$_base/health')).timeout(const Duration(seconds: 5));
      return r.statusCode == 200 && jsonDecode(r.body)['model_loaded'] == true;
    } catch (_) {
      return false;
    }
  }

  /// Upload one short video clip and get the recognised sign.
  Future<RecognitionResult> predict(String videoPath, {bool keepClip = false}) async {
    final req = http.MultipartRequest('POST', Uri.parse('$_base/predict'))
      ..headers.addAll(await _authHeaders())
      ..fields['keep_clip'] = keepClip ? '1' : '0'
      ..files.add(await http.MultipartFile.fromPath('video', videoPath));
    final streamed = await req.send().timeout(const Duration(seconds: 30));
    final body = await streamed.stream.bytesToString();
    if (streamed.statusCode != 200) {
      String msg = 'Server error ${streamed.statusCode}';
      try {
        msg = jsonDecode(body)['error'] ?? msg;
      } catch (_) {}
      throw Exception(msg);
    }
    return RecognitionResult.fromJson(jsonDecode(body));
  }

  List<SignInfo>? _signsCache;

  Future<List<SignInfo>> signs() async {
    if (_signsCache != null) return _signsCache!;
    final r = await http.get(Uri.parse('$_base/signs')).timeout(const Duration(seconds: 10));
    final list = (jsonDecode(r.body) as List)
        .map((e) => SignInfo.fromJson(Map<String, dynamic>.from(e)))
        .toList();
    _signsCache = list;
    return list;
  }

  Future<void> sendFeedback({int? predictionId, required String predictedLabel,
      String? correctLabel, String comment = ''}) async {
    final r = await http.post(
      Uri.parse('$_base/feedback'),
      headers: {'Content-Type': 'application/json', ...await _authHeaders()},
      body: jsonEncode({
        'prediction_id': predictionId,
        'predicted_label': predictedLabel,
        'correct_label': correctLabel,
        'comment': comment,
      }),
    );
    if (r.statusCode >= 300) throw Exception('Feedback failed (${r.statusCode})');
  }
}
