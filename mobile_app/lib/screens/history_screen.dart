import 'package:flutter/material.dart';
import 'package:intl/intl.dart';

import '../services/history_service.dart';
import '../services/settings_service.dart';
import '../services/tts_service.dart';

/// Recognition History & Favorites module.
class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  String _query = '';
  bool _favOnly = false;
  final _stream = HistoryService.instance.stream(); // subscribe once

  Future<void> _confirmClear() async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (_) => AlertDialog(
        title: const Text('Clear all history?'),
        content: const Text('Favourites will be deleted too.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context, false), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(context, true), child: const Text('Clear')),
        ],
      ),
    );
    if (ok == true) await HistoryService.instance.clearAll();
  }

  @override
  Widget build(BuildContext context) {
    final lang = SettingsService.instance.settings.value.language;
    return Scaffold(
      appBar: AppBar(
        title: const Text('History'),
        actions: [
          IconButton(onPressed: _confirmClear, icon: const Icon(Icons.delete_sweep_outlined)),
        ],
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
            child: TextField(
              decoration: const InputDecoration(
                  prefixIcon: Icon(Icons.search), hintText: 'Search signs', isDense: true),
              onChanged: (v) => setState(() => _query = v.toLowerCase()),
            ),
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12),
            child: Row(children: [
              ChoiceChip(
                  label: const Text('All'),
                  selected: !_favOnly,
                  onSelected: (_) => setState(() => _favOnly = false)),
              const SizedBox(width: 8),
              ChoiceChip(
                  avatar: const Icon(Icons.star, size: 18),
                  label: const Text('Favourites'),
                  selected: _favOnly,
                  onSelected: (_) => setState(() => _favOnly = true)),
            ]),
          ),
          Expanded(
            child: StreamBuilder(
              stream: _stream,
              builder: (context, snap) {
                if (snap.hasError) return Center(child: Text('${snap.error}'));
                if (!snap.hasData) return const Center(child: CircularProgressIndicator());
                final docs = snap.data!.docs.where((d) {
                  final m = d.data();
                  if (_favOnly && m['favorite'] != true) return false;
                  final t = '${m['textMs']} ${m['textEn']} ${m['label']}'.toLowerCase();
                  return _query.isEmpty || t.contains(_query);
                }).toList();
                if (docs.isEmpty) return const Center(child: Text('Nothing here yet.'));
                return ListView.separated(
                  itemCount: docs.length,
                  separatorBuilder: (_, __) => const Divider(height: 1),
                  itemBuilder: (context, i) {
                    final d = docs[i];
                    final m = d.data();
                    final text = (lang == 'en' && (m['textEn'] ?? '').toString().isNotEmpty)
                        ? m['textEn']
                        : m['textMs'];
                    final ts = m['createdAt']?.toDate();
                    final fav = m['favorite'] == true;
                    return Dismissible(
                      key: ValueKey(d.id),
                      direction: DismissDirection.endToStart,
                      background: Container(
                          color: Colors.red,
                          alignment: Alignment.centerRight,
                          padding: const EdgeInsets.only(right: 20),
                          child: const Icon(Icons.delete, color: Colors.white)),
                      onDismissed: (_) => HistoryService.instance.delete(d.id),
                      child: ListTile(
                        title: Text('$text', style: const TextStyle(fontWeight: FontWeight.w600)),
                        subtitle: Text([
                          if (ts != null) DateFormat('d MMM, h:mm a').format(ts),
                          '${((m['confidence'] ?? 0) * 100).toStringAsFixed(0)}%',
                        ].join(' · ')),
                        onTap: () => TtsService.instance.speak('$text'),
                        trailing: IconButton(
                          icon: Icon(fav ? Icons.star : Icons.star_border,
                              color: fav ? Colors.amber : null),
                          onPressed: () => HistoryService.instance.setFavorite(d.id, !fav),
                        ),
                      ),
                    );
                  },
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}
