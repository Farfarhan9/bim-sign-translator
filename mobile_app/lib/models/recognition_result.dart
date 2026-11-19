class Candidate {
  final String label;
  final String textMs;
  final String textEn;
  final double confidence;

  Candidate(this.label, this.textMs, this.textEn, this.confidence);

  factory Candidate.fromJson(Map<String, dynamic> j) => Candidate(
        j['label'] ?? '',
        j['text_ms'] ?? '',
        j['text_en'] ?? '',
        (j['confidence'] ?? 0).toDouble(),
      );

  String text(String lang) => (lang == 'en' && textEn.isNotEmpty) ? textEn : textMs;
}

class RecognitionResult {
  final String status; // ok | uncertain | no_hands
  final Candidate? best;
  final List<Candidate> top3;
  final int? predictionId;
  final double totalMs;

  RecognitionResult({required this.status, this.best, this.top3 = const [],
      this.predictionId, this.totalMs = 0});

  bool get isOk => status == 'ok';

  factory RecognitionResult.fromJson(Map<String, dynamic> j) {
    final top = ((j['top3'] ?? []) as List)
        .map((e) => Candidate.fromJson(Map<String, dynamic>.from(e)))
        .toList();
    return RecognitionResult(
      status: j['status'] ?? 'error',
      best: j['label'] == null ? null : Candidate.fromJson(j),
      top3: top,
      predictionId: j['prediction_id'],
      totalMs: (j['total_ms'] ?? 0).toDouble(),
    );
  }
}

class SignInfo {
  final String label;
  final String textMs;
  final String textEn;
  SignInfo(this.label, this.textMs, this.textEn);
  factory SignInfo.fromJson(Map<String, dynamic> j) =>
      SignInfo(j['label'], j['text_ms'] ?? j['label'], j['text_en'] ?? '');
}
