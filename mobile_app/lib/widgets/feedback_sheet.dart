import 'package:flutter/material.dart';

import '../models/recognition_result.dart';
import '../services/api_service.dart';
import '../services/settings_service.dart';

/// System Analytics & Feedback: "this translation was wrong" report.
Future<void> showFeedbackSheet(BuildContext context, RecognitionResult r) {
  return showModalBottomSheet(
    context: context,
    isScrollControlled: true,
    builder: (ctx) => Padding(
      padding: EdgeInsets.only(bottom: MediaQuery.of(ctx).viewInsets.bottom),
      child: _FeedbackForm(result: r),
    ),
  );
}

class _FeedbackForm extends StatefulWidget {
  final RecognitionResult result;
  const _FeedbackForm({required this.result});

  @override
  State<_FeedbackForm> createState() => _FeedbackFormState();
}

class _FeedbackFormState extends State<_FeedbackForm> {
  List<SignInfo> _signs = [];
  String? _correct;
  final _comment = TextEditingController();
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    ApiService.instance.signs().then((s) => setState(() => _signs = s)).catchError((_) {});
  }

  Future<void> _submit() async {
    setState(() => _busy = true);
    try {
      await ApiService.instance.sendFeedback(
        predictionId: widget.result.predictionId,
        predictedLabel: widget.result.best?.label ?? '',
        correctLabel: _correct,
        comment: _comment.text,
      );
      if (!mounted) return;
      final messenger = ScaffoldMessenger.of(context);
      Navigator.pop(context);
      messenger.showSnackBar(const SnackBar(content: Text('Thank you! Report sent.')));
    } catch (e) {
      setState(() => _busy = false);
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('$e')));
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final lang = SettingsService.instance.settings.value.language;
    final share = SettingsService.instance.settings.value.shareClips;
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.all(20),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text('Report wrong translation', style: Theme.of(context).textTheme.titleLarge),
            const SizedBox(height: 8),
            Text('App said: "${widget.result.best?.text(lang) ?? '-'}"'),
            const SizedBox(height: 16),
            DropdownButtonFormField<String>(
              value: _correct,
              isExpanded: true,
              decoration: const InputDecoration(labelText: 'What did you actually sign?'),
              items: _signs
                  .map((s) => DropdownMenuItem(
                      value: s.label, child: Text(lang == 'en' && s.textEn.isNotEmpty ? s.textEn : s.textMs)))
                  .toList(),
              onChanged: (v) => setState(() => _correct = v),
            ),
            const SizedBox(height: 12),
            TextField(
                controller: _comment,
                maxLines: 2,
                decoration: const InputDecoration(labelText: 'Comment (optional)')),
            const SizedBox(height: 8),
            Text(
              share
                  ? 'Your clip will be reviewed by an admin to improve the model.'
                  : 'Tip: enable "Help improve recognition" in Profile so admins can use your clip.',
              style: Theme.of(context).textTheme.bodySmall,
            ),
            const SizedBox(height: 16),
            FilledButton(
                onPressed: _busy ? null : _submit,
                child: Text(_busy ? 'Sending…' : 'Send report')),
          ],
        ),
      ),
    );
  }
}
