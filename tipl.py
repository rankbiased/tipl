import sys
import math
import time
from scipy.special import zeta

############################################################################
############################################################################

# Provides two instantiations of Algorithm 1 in the paper:
# 
# 	@inproceedings{sigir26moffat.
# 		author = "Alistair Moffat",
# 		title = "Targeted Parameter Selection for
# 			Rank-Biased Measurement",
# 		booktitle = "Proc. 49th ACM Int. Conf. Research and
# 			Development in Information Retrieval (SIGIR 2026)",
# 		pages = "4005--4009",
# 		url = "https://doi.org/10.1145/3805712.3809898",
# 	}
# 
# -- zigzag_inf(w1, res, dpth) which computes an (eta, alpha) solution 
# for the infinite case of a converging translated inverse power law (TIPL)
# distribution, and
# 
# -- zigzag_fin(w1, wd, dpth) which computes an (eta, alpha) solution 
# for the finite case of a non-converging (or converging) truncated
# translated inverse power law (TTIPL) distribution
# 
# If you use this code, please do me a favor and cite the paper.
# 
# Written by Alistair Moffat, ammoffat@unimelb.edu.au,
# December 2025 -- April 2026.

############################################################################
############################################################################

# Some overall notes:
#
#    e is used for the value eta throughout, e > 1 for infinite
#        distributions, and e > 0 for truncated ones
#    a is used for the value alpha throughout, a > 0
#    d is used for depth throughout
#    res is always a residual
#    norm is the current normalizing factor, the infinite or finite sum
#    w1 is the weight of the first item, after normalization
#    precision is the fidelity value for converging bounds
#    suffix _inf on functions denotes applicability to infinite distributions
#    suffix _fin on functions denotes applicability to  truncated distributions

############################################################################
############################################################################

# count calls to zeta() as part of the reporting

def myzeta(e, a):
	global zcalls
	zcalls += 1
	return zeta(e, a)

############################################################################
############################################################################

# compute a finite normalizing sum to depth dpth for
#    1 / (d + a - 1)**e
# via an exhastive summation, needed when e <= 1

def norm_true_fin(e, a, dpth):
	norm = 0.0
	for d in range(dpth, 0, -1):
		norm += 1/ (d + a - 1)**e
	return norm

############################################################################

# calculate lower and upper bounds on that same sum
#    1 / (d + a - 1)**e
# when d ranges from d=1 to d=dpth, by constructing geometric bands
# and drawing "rectangles" around each such band and summing lower and
# upper bounding areas
#
# allows faster computation when still away from final solution during
# which time a range in which the true value sits is likely good enough

def norm_bounds_fin(e, a, ratio, dpth):

	# can we do this the easy way?
	if e > 1.0:
		norm = myzeta(e, a) - myzeta(e, a + dpth)
		# and in this case the range is tight
		return (norm, norm)

	# or, are we forced to do it the exhausting way?
	if ratio < 1.0001:
		norm = norm_true_fin(e, a, dpth)
		# and again the range is tight
		return (norm, norm)

	# or, neither of those, in-between approach is to
	# do an approx calculation based on the ratio argument
	prevd = 1
	prevw = 1 / a**e
	norml = prevw
	normu = prevw

	thisd = int(ratio*prevd + 1)
	while thisd < dpth:

		# process next stopping point given by thisd
		thisw = 1 / (a + thisd - 1)**e
		
		# add on the bounds through the intervening gap
		norml += (thisd - prevd - 1) * thisw
		normu += (thisd - prevd - 1) * prevw

		# don't forget the current point
		norml += thisw
		normu += thisw

		# preserve current state, then jump forwards
		prevd = thisd
		prevw = thisw
		thisd = int(ratio*prevd + 1)
		
	# deal with the last interval/rectangle
	thisd = dpth
	thisw = 1 / (a + thisd - 1)**e
	norml += (thisd - prevd - 1) * thisw
	normu += (thisd - prevd - 1) * prevw
	norml += thisw
	normu += thisw

	return (norml, normu)

############################################################################
############################################################################

# generate a zone label for pair v relative to the target (w1, res);
# with generated label one of HH, LH, HL, LL, corresponding to colors
# yellow, red, blue and orange in Figures 4 and 8 in the paper

def label_pair_inf(v, w1, res):
	label = ""
	if v[0] < w1:
		label += "L"
	else:
		label += "H"
	if v[1] < res:
		label += "L"
	else:
		label += "H"
	return label

def print_pair_inf(v, w1, wd):
	print(f"({v[0]:6.4f}, {v[1]:6.4f}) => ", end="")
	print(label_pair_inf(v, w1, wd), end="")

############################################################################

# calculate w1 and res for infinite inverse power distributions,
# ratio is unused here and simply for symmetry with the finite truncated
# case that is coming in a little while

def compute_weights_inf(e, a, d, ratio=1.1):

	norm = myzeta(e, a)

	w1 = 1 / a**e / norm
	res = myzeta(e, a + d) / norm

	return (w1, res)

############################################################################
############################################################################

# calculate (e, a) parameters for infinite distributions, targeting a
# first weight of w1 and a residual at dpth of res

def zigzag_inf(w1, res, dpth, precision=1e-7, verbose=False, trace=False):

	# yes, I know this is naughty
	global zcalls

	# initial settings, hoping to be in an HH/yellow config that
	# overshoots both w1 and res
	e = 1.001
	a = 0.001

	# initial step sizes in the converging search process
	e_step = 0.05
	a_step = 0.10

	# the geometric growth ratio in the exponential stages of the
	# search, k in the pseudocode in the paper
	k_ratio = 1.1

	# various rates of change
	factor_dn = 0.5
	factor_up = k_ratio

	if verbose:
		print("----------------------------------------------")
		print("two-dimensional search, infinite distributions")
		print(f"target")
		print(f"    w1         : {w1:12.9f}")
		print(f"    residual   : {res:12.9f}", end="")
		print(f" at depth {dpth:6.1e}")

	# then a sanity check on what we have been asked to do
	if w1 + res >= 0.99:
		print("that parameter combination is not tenable")
		return (None, None)

	# some counters, in case stats are requested via verbose flag
	probes = 0
	zcalls = 0
	strt_time = time.process_time()

	if trace:
		print("------- starting")

	# pre-loop, to make sure that start point is in HH config
	this = compute_weights_inf(e, a, dpth)
	luck = label_pair_inf(this, w1, res)
	probes += 1
	while luck != "HH":
		# this loop boldly assumes that a suitable start point
		# will always be found, VERY BRAVE!
		if trace:
			print(f"    e = {e:7.5f}  ", end="")
			print(f"a = {a:7.5f}  ==>  {luck}", end="")
			print()
		a *= factor_dn
		e *= factor_up
		this = compute_weights_inf(e, a, dpth)
		luck = label_pair_inf(this, w1, res)
		probes += 1

	if trace:
		print(f"    e = {e:7.5f}  ", end="")
		print(f"a = {a:7.5f}  ==>  {luck}", end="")
		print()
		print("------- main loop")

	# this string is a log of what happened, will be written
	# to a log file at end if verbose is set
	what = f"what\teta\talpha\n0\t{e:8.6f}\t{a:8.6f}\n"
	# and if written, log file will have this filename
	wname = f"what-inf-{int(w1*100):03d}-{res:1.0e}-{dpth:010d}.txt"

	while e_step > precision or a_step > precision:

		# haven't reached desired precision yet, so try to take
		# another step forward staying in the HH/yellow zone

		# first preference: can we move to (e + e_step, a + a_step)?
		e_try = e + e_step
		a_try = a + a_step
		jump = compute_weights_inf(e_try, a_try, dpth)
		probes += 1
		luck = label_pair_inf(jump, w1, res)

		# ok, did we land in the target HH/yellow zone?
		if luck == "HH":
			# yes, it's safe, still in the HH zone
			e = e_try
			a = a_try
			if trace:
				print("D", end="", flush=True)
			what += f"0\t{e:8.6f}\t{a:8.6f}\n" 
			# and having tasted success, let's be
			# more optimistic next round
			e_step *= factor_up
			a_step *= factor_up
			# then go round to top of loop again
			continue
		else:
			# couldn't jump diagonally, landed outside
			# the HH/yellow zone
			if trace:
				print("d", end="", flush=True)
			what += f"1\t{e+e_step:8.6f}\t{a+a_step:8.6f}\n" 
			
		# ok, not HH/yellow, so where did that probe go to?
		if luck == "LH":
			# landed in the LH/red zone, so try
			# changing e without changing a
			e_try = e + e_step
			a_try = a
			jump2 = compute_weights_inf(e_try, a_try, dpth)
			luck2 = label_pair_inf(jump2, w1, res)
			probes += 1

			# any luck?
			if luck2 != "HH":
				# nope, still blocked, shrink the jumps
				if trace:
					print("e-", end="", flush=True)
				what += f"1\t{e+e_step:8.6f}\t{a:8.6f}\n" 
				e_step *= factor_dn
				a_step *= factor_dn
				continue

			# if here have succeeded, and can take the jump
			e = e_try
			if trace:
				print("E", end="", flush=True)
			what += f"0\t{e:8.6f}\t{a:8.6f}\n" 
			# and now rotate next jump direction downwards
			e_step *= factor_up
			a_step /= factor_up
			continue

		if luck == "HL":
			# or, landed in the HL/blue section, so try
			# changing a without changing e
			e_try = e
			a_try = a + a_step
			jump2 = compute_weights_inf(e_try, a_try, dpth)
			luck2 = label_pair_inf(jump2, w1, res)
			probes += 1

			# any luck?
			if luck2 != "HH":
				# nope, still blocked, shrink the jumps
				if trace:
					print("a-", end="", flush=True)
				what += f"1\t{e:8.6f}\t{a+a_step:8.6f}\n" 
				e_step *= factor_dn
				a_step *= factor_dn
				continue

			# if here have succeeded, and can take the jump
			a = a_try
			if trace:
				print("A", end="", flush=True)
			what += f"0\t{e:8.6f}\t{a:8.6f}\n" 
			# and now rotate next jump direction upwards
			a_step *= factor_up
			e_step /= factor_up
			continue

		# and this is the only option now left, no move possible
		if luck == "LL":
			# landed in the LL/orange zone, heading in desired
			# direction but went too far, so scale the two
			# steps and try again
			if trace:
				print("-", end="", flush=True)
			e_step *= factor_dn
			a_step *= factor_dn
			continue

	# now close the deal by picking the two midpoints of the two
	# current ranges, noting that the most recent thing that could
	# possibly have happened to arrive here is that both steps were
	# halved, so adding the steps takes the two estimates to the
	# mid-points of their respective bounded ranges
	e += e_step
	a += a_step

	# and now, some output information if required
	if trace:
		print()
		print("------- done")
	if verbose:
		elps_time = time.process_time() - strt_time
		print(f"solution")
		print(f"    eta        : {e:12.9f}")
		print(f"    alpha      : {a:12.9f}")
		print(f"    end e_step : {e_step:12.9f}")
		print(f"    end a_step : {a_step:12.9f}")
		print(f"resulting in")
		this = compute_weights_inf(e, a, dpth)
		print(f"    w1         : {this[0]:12.9f}")
		print(f"    residual   : {this[1]:12.9f}", end="")
		print(f" at depth {dpth:6.1e}")
		print("some stats")
		print(f"    probes     : {probes:12}")
		print(f"    zeta evals : {zcalls:12d}")
		print(f"    time       : {elps_time:12.3f} seconds")
		print("----------------------------------------------")
		print()

	# plus, if required, print that sequence of probes that got built up
	if trace:
		f = open(wname, "w")
		f.write(what)
		f.close()

	# and we now have what we were after
	return (e, a)

############################################################################
############################################################################

# now another set of the same functions, these ones for finite
# distributions, those of your with more Python knowledge than me will
# probably blanche at the amount of repeated code and will immediately
# see how to greatly streamline and blend the two versions together

# label a pair of (w1, wd) pair bounds for finite sums, this time
# including a "can't tell" option

def label_pair_fin(v, w1, wd):
	label = ""
	if v[0][1] < w1:
		label += "L"
	elif v[0][0] > w1:
		label += "H"
	else:
		label += "?"
	if v[1][1] < wd:
		label += "L"
	elif v[1][0] > wd:
		label += "H"
	else:
		label += "?"
	return label

############################################################################

# print a pair of (w1, wd) bounds and their LH labels, including
# an option for "can't tell"

def print_pair_fin(v, w1, wd):
	print(f"({v[0][0]:6.4f}, {v[0][1]:6.4f},"
		f"{v[1][0]:6.1e}, {v[1][1]:6.1e}) => ", end="")
	print(label_pair_fin(v, w1, wd), end="")

############################################################################

def compute_weights_fin(e, a, d, ratio):

	# get lower and upper bounds for norm
	norm = norm_bounds_fin(e, a, ratio, d)

	# calculate lower and upper bounds for each of w1 and wd
	w1_bnd = (1 / a**e / norm[1], 1 / a**e / norm[0])
	wd_bnd = (1 / (d - 1 + a)**e / norm[1], 1 / (d - 1 + a)**e / norm[0])

	# yes, returning two pairs, each a lower and upper for that ratio
	return (w1_bnd, wd_bnd)

######################################################################

def zigzag_fin(w1, wd, dpth, precision=1e-7, verbose=False, trace=False):

	# yes, I know this is naughty
	global zcalls

	# the same counters as for the infinite case
	probes = 0
	zcalls = 0
	strt_time = time.process_time()

	# different settings, but still hoping to find the HH/yellow zone
	# with these settings or ones near them
	e = 0.600
	a = 0.001

	# initial step sizes in the converging search process
	e_step = 0.10
	a_step = 1.00

	# the geometric growth ratio in the exponential stages of the
	# search, k in the pseudocode in the paper
	k_ratio = 1.1

	# various rates of change, the first one is used for approximate
	# summations when computing normalizing constants with e<=1 when
	# calls to zeta() cannot be used
	ratio = 1.5
	factor_dn = 0.5
	factor_up = k_ratio

	if verbose:
		print("-----------------------------------------------")
		print("two-dimensional search, truncated distributions")
		print(f"target")
		print(f"    w1         : {w1:12.9f}")
		print(f"    wd         : {wd:12.9f}", end="")
		print(f" at depth {dpth:6.1e}")

	# then a sanity check on what we have been asked to do
	if w1 + (dpth-1) * wd >= 0.99:
		print("that parameter combination is not tenable")
		return (None, None)

	if trace:
		print("------- starting")

	# pre-loop, to make sure that start point is in HH config
	this = compute_weights_fin(e, a, dpth, 1.0)
	luck = label_pair_fin(this, w1, wd)
	probes += 1
	while luck != "HH":
		# this loop boldly assumes that a suitable start point
		# will always be found, BRAVE!
		if trace:
			print(f"    e = {e:7.5f}  ", end="")
			print(f"a = {a:7.5f}  ==>  {luck}", end="")
			print()
		# and yes, this step found by trial and error
		e = e + 0.01
		this = compute_weights_fin(e, a, dpth, 1.0)
		luck = label_pair_fin(this, w1, wd)
		probes += 1

	if trace:
		print(f"    e = {e:7.5f}  ", end="")
		print(f"a = {a:7.5f}  ==>  {luck}", end="")
		print()
		print("------- main loop")

	# this string is a log of what happened, will be written
	# to a log file at end if verbose is set
	what = f"what\teta\talpha\n0\t{e:8.6f}\t{a:8.6f}\n" 
	# and if written, log file will have this filename
	wname = f"what-fin-{int(w1*100):03d}-{wd:1.0e}-{dpth:010d}.txt"

	while e_step > precision or a_step > precision:
		
		# haven't reached desired precision yet, so try to take
		# another step forward staying in the HH/yellow zone

		# first preference: can we move to (e + e_step, a + a_step)?
		e_try = e + e_step
		a_try = a + a_step
		jump = compute_weights_fin(e_try, a_try, dpth, ratio)
		probes += 1
		luck = label_pair_fin(jump, w1, wd)

		# preliminary check: did we get sufficient accuracy in the 
		# summation to be able to proceed?
		if "?" in luck:
			# nope, did not, so increase approximation
			# fidelity and then try the same jump again
			ratio = 1.0 + (ratio - 1) * factor_dn
			if trace:
				print("v", end="", flush=True)
			continue

		# safe to proceed, did we land in the HH/yellow zone?
		if luck == "HH":
			# yes, it's safe, definitely still in the HH zone
			e = e_try
			a = a_try
			if trace:
				print("D", end="", flush=True)
			what += f"0\t{e:8.6f}\t{a:8.6f}\n" 
			# and having tasted success, let's be
			# more optimistic next round, including
			# the approximation ratio too
			e_step *= factor_up
			a_step *= factor_up
			ratio = 1.0 + (ratio - 1.0) * factor_up
			# then go round to top of loop again
			continue
		else:
			# couldn't jump diagonally, landed outside
			# the HH/yellow zone
			if trace:
				print("d", end="", flush=True)
			what += f"1\t{e+e_step:8.6f}\t{a+a_step:8.6f}\n" 
			
		# ok, not HH/yellow, so where did that probe go to?
		if luck == "LH":
			# landed in the LH/red zone, so try
			# changing e without changing a
			e_try = e + e_step
			a_try = a
			jump2 = compute_weights_fin(e_try, a_try, dpth, ratio)
			luck2 = label_pair_fin(jump2, w1, wd)
			probes += 1

			# any luck, part 1?
			if "?" in luck2:
				# nope, approximations not good enough
				if trace:
					print("v", end="", flush=True)
				ratio = 1.0 + (ratio - 1) * factor_dn
				continue

			# any luck, part 2?
			if luck2 != "HH":
				# nope, not in HH/yellow, shrink the aim
				if trace:
					print("e-", end="", flush=True)
				what += f"1\t{e+e_step:8.6f}\t{a:8.6f}\n" 
				e_step *= factor_dn
				a_step *= factor_dn
				continue

			# if here have succeeded, and can take the jump
			e = e_try
			if trace:
				print("E", end="", flush=True)
			what += f"0\t{e:8.6f}\t{a:8.6f}\n" 
			# and now rotate next jump direction downwards
			e_step *= factor_up
			a_step /= factor_up
			continue

		if luck == "HL":
			# or, landed in the HL/blue section, so try
			# changing a without changing e
			e_try = e
			a_try = a + a_step
			jump2 = compute_weights_fin(e_try, a_try, dpth, ratio)
			luck2 = label_pair_fin(jump2, w1, wd)
			probes += 1

			# any luck, part 1?
			if "?" in luck2:
				# nope, approximations not good enough
				if trace:
					print("v", end="", flush=True)
				ratio = 1.0 + (ratio - 1) * factor_dn
				continue

			# any luck, part 2?
			if luck2 != "HH":
				# nope, not in HH/yellow, shrink the aim
				if trace:
					print("a-", end="", flush=True)
				what += f"1\t{e:8.6f}\t{a+a_step:8.6f}\n" 
				e_step *= factor_dn
				a_step *= factor_dn
				continue

			# if here have succeeded, and can take the jump
			a = a_try
			if trace:
				print("A", end="", flush=True)
			what += f"0\t{e:8.6f}\t{a:8.6f}\n" 
			# and now rotate next jump direction downwards
			e_step /= factor_up
			a_step *= factor_up
			continue

		# and this is the only option now left, no move possible
		if luck == "LL":
			# landed in the LL/orange zone, heading in desired
			# direction but went too far, so scale the
			# two steps and try again
			if trace:
				print("-", end="", flush=True)
			e_step *= factor_dn
			a_step *= factor_dn
			continue

	# now close the deal by picking the two midpoints of the two
	# current ranges, noting that the most recent thing that could
	# possibly have happened to arrive here is that both steps were
	# halved, so adding the steps takes the two estimates to the
	# mid-points of their respective bounded ranges
	e += e_step
	a += a_step

	# and now, some output information if required
	if trace:
		print()
		print("------- done")
	if verbose:
		elps_time = time.process_time() - strt_time
		print(f"solution")
		print(f"    eta        : {e:12.9f}")
		print(f"    alpha      : {a:12.9f}")
		print(f"    end e_step : {e_step:12.9f}")
		print(f"    end a_step : {a_step:12.9f}")
		print(f"resulting in")
		this = compute_weights_fin(e, a, dpth, 1.0)
		print(f"    w1         : {this[0][0]:12.9f}")
		print(f"    wd         : {this[1][0]:12.9f}", end="")
		print(f" at depth {dpth:6.1e}")
		print("some stats")
		print(f"    probes     : {probes:12}")
		print(f"    zeta evals : {zcalls:12d}")
		print(f"    time       : {elps_time:12.3f} seconds")
		print("-----------------------------------------------")
		print()

	# plus, if required, print that sequence of probes that got built up
	if trace:
		f = open(wname, "w")
		f.write(what)
		f.close()

	# and we now have what we were after
	return (e, a)

############################################################################
############################################################################

# testing zone -- derive the parameters used in Fig 3 (infinite
# distributions) and Figure 7 (finite/truncated distributions)

if __name__ == "__main__":


	# the fidelity of the results, \eps in the pseudocode in the paper
	precision = 1e-7

	# do we want a report once the parameters have been found?
	verbose = True

	# do we want probe-by-probe trace files written while the parameter
	# search is underway? To let Alistair draw Figures 4 and 8??
	trace = False

	# both figures have 0.05 as the target for the first weight
	w1 = 0.05

	# two-dimensional search, infinite distributions in Figure 3
	test_inf = [
		(w1, 0.1, 1000),
		(w1, 0.1, 1000000),
		(w1, 0.1, 1000000000)]

	for (w1, res, dpth) in test_inf:
		(e, a) = zigzag_inf(w1, res, dpth, precision, verbose, trace)


	# two-dimensional search, finite/truncated distributions in Figure 7
	test_fin = [
		(w1, 1e-6, 1000),
		(w1, 1e-7, 100000),
		(w1, 1e-8, 10000000),
		]

	for (w1, wd, dpth) in test_fin:
		(e, a) = zigzag_fin(w1, wd, dpth, precision, verbose, trace)

############################################################################
############################################################################
