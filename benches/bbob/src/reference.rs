use std::{
    ffi::CStr,
    marker::PhantomData,
    ptr::NonNull,
    sync::{Mutex, MutexGuard, PoisonError},
};

use coco_sys as ffi;

// COCO has process-global state, including the log level.
static COCO: Mutex<()> = Mutex::new(());

pub fn version() -> &'static str {
    CStr::from_bytes_with_nul(ffi::coco_version)
        .unwrap()
        .to_str()
        .unwrap()
}

pub struct Suite {
    raw: NonNull<ffi::coco_suite_t>,
    _access: MutexGuard<'static, ()>,
}

impl Suite {
    pub fn bbob() -> Self {
        let access = COCO.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the strings are terminated and valid for the duration of the calls.
        // The guard provides exclusive access to COCO until the suite is freed.
        let raw = unsafe {
            ffi::coco_set_log_level(c"error".as_ptr());
            ffi::coco_suite(c"bbob".as_ptr(), c"instances: 1-15".as_ptr(), c"".as_ptr())
        };
        Self {
            raw: NonNull::new(raw).expect("COCO bbob suite"),
            _access: access,
        }
    }

    #[cfg(test)]
    pub fn number_of_problems(&self) -> usize {
        // SAFETY: the suite is live and exclusively owned by self.
        unsafe { ffi::coco_suite_get_number_of_problems(self.raw.as_ptr()) }
    }

    pub fn problem(
        &mut self,
        function: usize,
        dimension: usize,
        instance: usize,
    ) -> Option<Problem<'_>> {
        // SAFETY: the suite is live. COCO returns a new owned problem or null.
        // The returned problem borrows the suite so both live until the problem is freed.
        let raw = unsafe {
            ffi::coco_suite_get_problem_by_function_dimension_instance(
                self.raw.as_ptr(),
                function,
                dimension,
                instance,
            )
        };
        Some(Problem {
            raw: NonNull::new(raw)?,
            _suite: PhantomData,
        })
    }
}

impl Drop for Suite {
    fn drop(&mut self) {
        // SAFETY: this is the only owner, and any created problem has been dropped.
        unsafe { ffi::coco_suite_free(self.raw.as_ptr()) };
    }
}

pub struct Problem<'suite> {
    raw: NonNull<ffi::coco_problem_t>,
    _suite: PhantomData<&'suite mut Suite>,
}

impl Problem<'_> {
    pub fn id(&self) -> &str {
        // SAFETY: COCO owns a terminated ID for as long as the problem is live.
        unsafe { CStr::from_ptr(ffi::coco_problem_get_id(self.raw.as_ptr())) }
            .to_str()
            .unwrap()
    }

    pub fn dimension(&self) -> usize {
        // SAFETY: self owns a live problem.
        unsafe { ffi::coco_problem_get_dimension(self.raw.as_ptr()) }
    }

    pub fn initial_solution(&self, point: &mut [f64]) {
        assert_eq!(point.len(), self.dimension());
        // SAFETY: self owns a live problem and point has exactly dimension elements.
        unsafe { ffi::coco_problem_get_initial_solution(self.raw.as_ptr(), point.as_mut_ptr()) };
    }

    pub fn evaluate(&mut self, point: &[f64]) -> f64 {
        assert_eq!(point.len(), self.dimension());
        let mut value = 0.0;
        // SAFETY: self uniquely owns the problem, the input matches its dimension,
        // and the BBOB suite has one objective.
        unsafe { ffi::coco_evaluate_function(self.raw.as_ptr(), point.as_ptr(), &mut value) };
        value
    }

    pub fn evaluations(&self) -> usize {
        // SAFETY: self owns a live problem.
        unsafe { ffi::coco_problem_get_evaluations(self.raw.as_ptr()) }
    }

    pub fn best_value(&self) -> f64 {
        // SAFETY: self owns a live single-objective problem.
        unsafe { ffi::coco_problem_get_best_value(self.raw.as_ptr()) }
    }
}

impl Drop for Problem<'_> {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the problem obtained by direct suite lookup.
        unsafe { ffi::coco_problem_free(self.raw.as_ptr()) };
    }
}
