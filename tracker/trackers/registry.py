"""Tracker selection and defaults shared by both tracking entry points."""
from .arcsort_tracker import ARCSortTracker
from .boosttrack_tracker import BoostTrackPlusPlus
from .botsort_tracker import BotTracker
from .byte_tracker import ByteTracker
from .c_biou_tracker import C_BIoUTracker
from .deepsort_tracker import DeepSortTracker
from .fast_tracker import FastTracker
from .hybridsort_tracker import HybridSortTracker
from .improassoc_tracker import ImproAssocTracker
from .ocsort_tracker import OCSortTracker
from .sort_tracker import SortTracker
from .sparse_tracker import SparseTracker
from .strongsort_tracker import StrongSortTracker
from .tracktrack_tracker import TrackTrackTracker
from .ucmc_tracker import UCMCTracker


TRACKER_DICT = {
    'sort': SortTracker,
    'bytetrack': ByteTracker,
    'botsort': BotTracker,
    'c_bioutrack': C_BIoUTracker,
    'ocsort': OCSortTracker,
    'deepsort': DeepSortTracker,
    'strongsort': StrongSortTracker,
    'sparsetrack': SparseTracker,
    'ucmctrack': UCMCTracker,
    'hybridsort': HybridSortTracker,
    'tracktrack': TrackTrackTracker,
    'improassoc': ImproAssocTracker,
    'fasttrack': FastTracker,
    'boosttrackpp': BoostTrackPlusPlus,
    'boosttrack++': BoostTrackPlusPlus,
    'arcsort': ARCSortTracker,
}


def parse_tracker_args(parser):
    parser.add_argument('--tracker', default='sort', choices=TRACKER_DICT)
    parser.add_argument('--reid', action='store_true', help='enable optional appearance matching')
    parser.add_argument('--conf_thresh', type=float, help='high detection threshold')
    parser.add_argument('--conf_thresh_low', type=float, default=0.1, help='low detection threshold')
    parser.add_argument('--init_thresh', type=float, help='minimum score for a new track')
    parser.add_argument('--cmc_method', help='orb, sift, ecc, none, or sparse (ARC-SORT)')
    parser.add_argument('--s_sim_corr', action='store_true',
                        help='BoostTrack++ corrected shape similarity (paper formula)')
    parser.add_argument('--arcsort_preset', choices=('sportsmot', 'dancetrack'), default='sportsmot')
    parser.add_argument('--arcsort_output_box', choices=('detection', 'kalman'), default='detection',
                        help='ARC-SORT 0.1.1 reports detections, the paper reports Kalman boxes')
    args = parser.parse_args()
    cls = TRACKER_DICT[args.tracker]
    high, initial, cmc = 0.2, 0.3, 'orb'
    if cls is BoostTrackPlusPlus:
        high = 0.4 if getattr(args, 'dataset', '').lower() == 'mot20' else 0.6
        initial = high if args.conf_thresh is None else args.conf_thresh
        cmc = 'ecc'
    elif cls is ARCSortTracker:
        high, initial, cmc = 0.6, 0.7, 'sparse'
    if args.conf_thresh is None:
        args.conf_thresh = high
    if args.init_thresh is None:
        args.init_thresh = initial
    if args.cmc_method is None:
        args.cmc_method = cmc
    return args
