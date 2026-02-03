INPUT_SCHEMA = {
    'text': {
        'type': str,
        'required': True,
    },
    'ref_audio': {
        'type': str,
        'required': True,
    },
    'ref_text': {
        'type': str,
        'required': True,
    },
    'seed': {
        'type': int,
        'required': False,
        'default': None
    }
}
