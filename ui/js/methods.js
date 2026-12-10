// The only place in the UI that names a method. Keyed by the server's method id;
// an unknown id falls back to the label the server sends. Colours tell the Compare
// rows apart and imply no ranking.
export const METHODS = {
  final: {name: 'Our model (temporal)', color: '#235b49'},
  clip: {name: 'CLIP baseline', color: '#2f5f8a'},
  old_tcn: {name: 'Old model', color: '#7b5e8b',
            caveat: 'Decoder settings for the old model are borrowed, not tuned for it.'},
};

export const methodName = (id, label = id) => METHODS[id]?.name ?? label;
export const methodColor = id => METHODS[id]?.color ?? '#586663';
export const methodCaveat = id => METHODS[id]?.caveat ?? '';
